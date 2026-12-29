"""
NLP Text Preprocessing Utilities using NLTK.

Implements the complete text cleaning & preprocessing pipeline:
1. Placeholder replacement ({product_purchased} -> actual product name or empty)
2. Lowercasing
3. URL, email, HTML, and numeric/noise removal
4. Punctuation removal
5. NLTK word tokenization
6. English stopword removal (keeping key negation/urgency words like 'not', 'no', 'never')
7. Porter stemming (offline-safe, no external WordNet download required)
"""

from __future__ import annotations

import re
from typing import Dict, List

import nltk
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Keep sentiment/negation cues that matter for support ticket meaning & urgency
_KEEP_WORDS = {
    "no", "not", "nor", "never", "cant", "cannot", "won't", "didn't",
    "doesn't", "isn't", "aren't", "wasn't", "weren't", "haven't", "hasn't",
    "against", "before", "after", "down", "off", "over", "under", "again",
}

def _load_nltk_stopwords() -> tuple[set[str], str]:
    """Load NLTK English stopwords if accessible, else fall back cleanly."""
    try:
        from nltk.corpus import stopwords
        words = set(stopwords.words("english"))
        return words - _KEEP_WORDS, "nltk"
    except Exception:
        try:
            nltk.download("stopwords", quiet=True)
            from nltk.corpus import stopwords
            words = set(stopwords.words("english"))
            return words - _KEEP_WORDS, "nltk"
        except Exception:
            return set(ENGLISH_STOP_WORDS) - _KEEP_WORDS, "sklearn-fallback"


def _load_tokenizer():
    """Return NLTK word_tokenize if accessible, else regex tokenizer fallback."""
    try:
        from nltk.tokenize import word_tokenize
        _ = word_tokenize("test ticket")
        return word_tokenize, "nltk"
    except Exception:
        try:
            nltk.download("punkt", quiet=True)
            nltk.download("punkt_tab", quiet=True)
            from nltk.tokenize import word_tokenize
            _ = word_tokenize("test ticket")
            return word_tokenize, "nltk"
        except Exception:
            return lambda s: re.findall(r"[a-z]+", s), "regex-fallback"


BASE_STOPWORDS, STOPWORDS_BACKEND = _load_nltk_stopwords()
_TOKENIZE_FN, TOKENIZER_BACKEND = _load_tokenizer()
# High-frequency template noise words in the Kaggle synthetic dataset (optional toggle)
TEMPLATE_NOISE_WORDS = {"please", "assist", "im", "ive", "hi", "hello", "dear", "thanks", "thank"}

STEMMER = PorterStemmer()

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\S+@\S+\.\S+")
_HTML_RE = re.compile(r"<[^>]+>")
_PLACEHOLDER_RE = re.compile(r"\{product_purchased\}", re.IGNORECASE)
_VERSION_RE = re.compile(r"\b\d+(?:\.\d+)+\b")
_NON_ALPHA_RE = re.compile(r"[^a-z\s]")
_MULTI_SPACE_RE = re.compile(r"\s+")


def clean_raw_text(
    text: str,
    product_name: str | None = None,
    replace_placeholder: bool = True,
) -> str:
    """Clean raw support ticket text before tokenization."""
    if not isinstance(text, str):
        return ""

    out = text
    if replace_placeholder:
        replacement = f" {product_name} " if product_name and isinstance(product_name, str) else " "
        out = _PLACEHOLDER_RE.sub(replacement, out)

    out = out.lower()
    out = _HTML_RE.sub(" ", out)
    out = _URL_RE.sub(" ", out)
    out = _EMAIL_RE.sub(" ", out)
    out = _VERSION_RE.sub(" ", out)
    out = _NON_ALPHA_RE.sub(" ", out)
    out = _MULTI_SPACE_RE.sub(" ", out).strip()
    return out


def preprocess_with_steps(
    text: str,
    product_name: str | None = None,
    remove_template_noise: bool = False,
) -> Dict[str, object]:
    """
    Run the full NLTK preprocessing pipeline and return every intermediate step
    for educational / UI inspection.
    """
    raw = text if isinstance(text, str) else ""
    lowercased = _PLACEHOLDER_RE.sub(
        f" {product_name} " if product_name else " ", raw
    ).lower()
    no_noise = clean_raw_text(raw, product_name=product_name, replace_placeholder=True)

    # Tokenize with NLTK (or safe fallback if corpus path is restricted)
    tokens = _TOKENIZE_FN(no_noise)

    sw = BASE_STOPWORDS | TEMPLATE_NOISE_WORDS if remove_template_noise else BASE_STOPWORDS
    no_stopwords: List[str] = [t for t in tokens if t not in sw and len(t) > 1]
    stemmed: List[str] = [STEMMER.stem(t) for t in no_stopwords]

    return {
        "raw": raw,
        "lowercased": lowercased.strip(),
        "cleaned_no_punct": no_noise,
        "tokens": tokens,
        "tokens_no_stopwords": no_stopwords,
        "stemmed_tokens": stemmed,
        "final_text": " ".join(stemmed),
        "raw_word_count": len(raw.split()),
        "token_count": len(tokens),
        "final_token_count": len(stemmed),
        "stopwords_removed": len(tokens) - len(no_stopwords),
    }


def preprocess_text(text: str, product_name: str | None = None) -> str:
    """Fast NLTK preprocessing returning space-joined stemmed tokens for sklearn."""
    if not isinstance(text, str) or not text.strip():
        return ""
    cleaned = clean_raw_text(text, product_name=product_name, replace_placeholder=True)
    tokens = _TOKENIZE_FN(cleaned)
    return " ".join(
        STEMMER.stem(t) for t in tokens if t not in BASE_STOPWORDS and len(t) > 1
    )


def preprocess_series(texts, products=None) -> List[str]:
    """Preprocess an iterable of ticket texts (optionally paired with product names)."""
    if products is None:
        return [preprocess_text(t) for t in texts]
    return [preprocess_text(t, p) for t, p in zip(texts, products)]
