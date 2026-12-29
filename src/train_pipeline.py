"""
End-to-End Training & Evaluation Pipeline for Support Ticket Classification.

Runs Steps 1-8 of Future Interns ML Task 2 (2026):
  1. Dataset Loading & Exploration (customer_support_tickets.csv)
  2. Data Cleaning (missing value audit, duplicate removal, placeholder handling)
  3. NLTK Text Preprocessing (lowercasing, regex, tokenization, stopwords, stemming)
  4. Feature Extraction (TF-IDF & Bag of Words comparison)
  5. Model Suite A: Honest Raw Kaggle Label Benchmark (4 Scikit-learn models)
     + Chi-square / Cramér's V Statistical Independence Signal Audit
  6. Model Suite B: Operational Semantic Category Classifier (5 categories)
     + Hybrid Priority Engine applied across all tickets
  7. Evaluation (Accuracy, Precision, Recall, F1, Confusion Matrix, Class-wise reports)
  8. Save cleaned dataset, trained pipelines (.joblib), and full JSON metrics.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.nlp_utils import preprocess_series
from src.priority_engine import map_kaggle_priority_3, predict_priority
from src.semantic_data import SUBJECT_TO_BUSINESS_CATEGORY, build_semantic_corpus

DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def cramers_v_test(series_a: pd.Series, series_b: pd.Series) -> Dict[str, float]:
    """Compute Chi-square statistic, p-value, and Cramér's V effect size."""
    ct = pd.crosstab(series_a, series_b)
    chi2, p_val, dof, _ = chi2_contingency(ct)
    n = ct.to_numpy().sum()
    min_dim = min(ct.shape) - 1
    v = float(np.sqrt(chi2 / (n * min_dim))) if min_dim > 0 and n > 0 else 0.0
    return {
        "chi2": round(float(chi2), 2),
        "p_value": round(float(p_val), 4),
        "dof": int(dof),
        "cramers_v": round(v, 4),
    }


def make_classifiers() -> Dict[str, Any]:
    """Return the 4 Scikit-learn classification models to benchmark."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, C=1.5, random_state=42),
        "Linear SVM": CalibratedClassifierCV(
            LinearSVC(C=1.0, random_state=42, max_iter=3000), cv=3
        ),
        "Multinomial Naive Bayes": MultinomialNB(alpha=0.5),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, max_depth=20, random_state=42, n_jobs=1
        ),
    }


def evaluate_suite(
    texts: pd.Series,
    labels: pd.Series,
    vectorizer_type: str = "tfidf",
    max_features: int = 4000,
    ngram_range=(1, 2),
    test_size: float = 0.2,
    run_cv: bool = True,
    cv_folds: int = 5,
    sub_df_raw_texts: pd.Series | None = None,
) -> Dict[str, Any]:
    """Train & evaluate all 4 models on a stratified train/test split."""
    classes = sorted(labels.unique().tolist())
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=test_size, stratify=labels, random_state=42
    )
    raw_test_idx = X_test.index

    majority_baseline = float(y_train.value_counts(normalize=True).iloc[0])
    results: Dict[str, Any] = {}
    best_name = ""
    best_f1 = -1.0
    best_pipe = None

    for name, clf in make_classifiers().items():
        if vectorizer_type == "tfidf":
            vec = TfidfVectorizer(
                max_features=max_features,
                ngram_range=ngram_range,
                sublinear_tf=True,
                min_df=1 if len(texts) < 600 else 2,
            )
        else:
            vec = CountVectorizer(
                max_features=max_features,
                ngram_range=ngram_range,
                min_df=1 if len(texts) < 600 else 2,
            )

        pipe = Pipeline([("vectorizer", vec), ("classifier", clf)])

        cv_mean = None
        cv_std = None
        if run_cv:
            skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
            # Use fewer estimators inside RF CV? Keep exact same for honesty (fast enough)
            cv_scores = cross_val_score(pipe, texts, labels, cv=skf, scoring="f1_weighted")
            cv_mean = round(float(cv_scores.mean()), 4)
            cv_std = round(float(cv_scores.std()), 4)

        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        acc = float(accuracy_score(y_test, y_pred))
        prec_w = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))
        rec_w = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))
        f1_w = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
        f1_m = float(f1_score(y_test, y_pred, average="macro", zero_division=0))

        cm = confusion_matrix(y_test, y_pred, labels=classes).tolist()
        report = classification_report(
            y_test, y_pred, labels=classes, output_dict=True, zero_division=0
        )

        # Clean rounding for JSON
        class_metrics = []
        for c in classes:
            r = report.get(c, {})
            class_metrics.append(
                {
                    "class": c,
                    "precision": round(float(r.get("precision", 0)), 4),
                    "recall": round(float(r.get("recall", 0)), 4),
                    "f1": round(float(r.get("f1-score", 0)), 4),
                    "support": int(r.get("support", 0)),
                }
            )

        results[name] = {
            "accuracy": round(acc, 4),
            "precision_weighted": round(prec_w, 4),
            "recall_weighted": round(rec_w, 4),
            "f1_weighted": round(f1_w, 4),
            "f1_macro": round(f1_m, 4),
            "cv_f1_mean": cv_mean,
            "cv_f1_std": cv_std,
            "confusion_matrix": cm,
            "class_metrics": class_metrics,
        }

        score_for_rank = cv_mean if cv_mean is not None else f1_w
        if score_for_rank > best_f1:
            best_f1 = score_for_rank
            best_name = name
            best_pipe = pipe

    # Sample holdout predictions from the best model
    sample_preds: List[Dict[str, Any]] = []
    if best_pipe is not None and sub_df_raw_texts is not None:
        y_pred_best = best_pipe.predict(X_test)
        probs = None
        if hasattr(best_pipe, "predict_proba"):
            probs = best_pipe.predict_proba(X_test)
            pipe_classes = list(best_pipe.classes_)
        else:
            pipe_classes = classes
        for pos, (idx, true_lbl, pred_lbl) in enumerate(zip(raw_test_idx, y_test, y_pred_best)):
            if pos >= 15:
                break
            conf = float(np.max(probs[pos])) if probs is not None else None
            sample_preds.append(
                {
                    "text": str(sub_df_raw_texts.loc[idx])[:220],
                    "actual": str(true_lbl),
                    "predicted": str(pred_lbl),
                    "confidence": round(conf, 3) if conf is not None else None,
                    "correct": bool(true_lbl == pred_lbl),
                }
            )

    return {
        "classes": classes,
        "vectorizer": vectorizer_type,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "majority_baseline": round(majority_baseline, 4),
        "best_model": best_name,
        "models": results,
        "sample_predictions": sample_preds,
        "_best_pipe": best_pipe,
    }


def extract_top_features_logreg(pipe: Pipeline, top_k: int = 10) -> Dict[str, List[Dict[str, Any]]]:
    """Extract top positive weighted n-grams per class from Logistic Regression."""
    vec = pipe.named_steps["vectorizer"]
    clf = pipe.named_steps["classifier"]
    if not hasattr(clf, "coef_"):
        return {}
    feature_names = np.array(vec.get_feature_names_out())
    out: Dict[str, List[Dict[str, Any]]] = {}
    for idx, cls_name in enumerate(clf.classes_):
        coefs = clf.coef_[idx]
        top_idx = np.argsort(coefs)[-top_k:][::-1]
        out[str(cls_name)] = [
            {"term": str(feature_names[i]), "weight": round(float(coefs[i]), 3)}
            for i in top_idx
        ]
    return out


def main() -> None:
    t0 = time.time()
    print("=" * 68)
    print("Future Interns Task 2 - Support Ticket Classification Pipeline")
    print("=" * 68)

    # ── STEP 1: Load & Explore Raw CSV ────────────────────────────────────
    raw_path = DATA_DIR / "customer_support_tickets.csv"
    df_raw = pd.read_csv(raw_path)
    raw_shape = df_raw.shape
    raw_missing = df_raw.isnull().sum().to_dict()
    full_dups = int(df_raw.duplicated().sum())
    text_pair_dups = int(df_raw.duplicated(subset=["Ticket Subject", "Ticket Description"]).sum())
    desc_dups = int(df_raw.duplicated(subset=["Ticket Description"]).sum())
    placeholder_count = int(
        df_raw["Ticket Description"].fillna("").str.contains(r"\{product_purchased\}", regex=True).sum()
    )

    # Structural missingness by Ticket Status
    miss_cols = [
        "First Response Time",
        "Time to Resolution",
        "Resolution",
        "Customer Satisfaction Rating",
    ]
    missing_by_status = {}
    for status, grp in df_raw.groupby("Ticket Status"):
        missing_by_status[str(status)] = {
            "total": int(len(grp)),
            **{c: int(grp[c].isnull().sum()) for c in miss_cols},
        }

    print(f"[1] Loaded raw CSV: {raw_shape[0]:,} rows x {raw_shape[1]} cols")
    print(f"    Full dups: {full_dups} | Subject+Desc dups: {text_pair_dups} | Desc dups: {desc_dups}")
    print(f"    Rows containing {{product_purchased}} placeholder: {placeholder_count:,}")

    # ── STEP 2: Statistical Signal Audit (Raw Kaggle Labels) ──────────────
    signal_tests = {
        "Subject vs Ticket Type": cramers_v_test(df_raw["Ticket Subject"], df_raw["Ticket Type"]),
        "Subject vs Ticket Priority": cramers_v_test(df_raw["Ticket Subject"], df_raw["Ticket Priority"]),
        "Ticket Type vs Priority": cramers_v_test(df_raw["Ticket Type"], df_raw["Ticket Priority"]),
        "Channel vs Priority": cramers_v_test(df_raw["Ticket Channel"], df_raw["Ticket Priority"]),
        "Status vs Priority": cramers_v_test(df_raw["Ticket Status"], df_raw["Ticket Priority"]),
    }
    print("\n[2] Chi-Square Independence Audit:")
    for k, v in signal_tests.items():
        print(f"    {k:28s}: chi2={v['chi2']:6.2f}, p={v['p_value']:.4f}, V={v['cramers_v']:.4f}")

    # ── STEP 3: Data Cleaning & NLTK Preprocessing ────────────────────────
    df_clean = df_raw.drop_duplicates(
        subset=["Ticket Subject", "Ticket Description"], keep="first"
    ).copy()
    df_clean.reset_index(drop=True, inplace=True)

    # Parse timestamps safely for analytics
    for dt_col in ["Date of Purchase", "First Response Time", "Time to Resolution"]:
        df_clean[dt_col] = pd.to_datetime(df_clean[dt_col], errors="coerce")

    # Compute resolution & first response hours on closed tickets (honest NaN otherwise)
    df_clean["purchase_to_resolution_hrs"] = (
        (df_clean["Time to Resolution"] - df_clean["First Response Time"]).dt.total_seconds() / 3600.0
    )
    # Only keep valid non-negative turnaround durations
    df_clean.loc[
        df_clean["purchase_to_resolution_hrs"] < 0, "purchase_to_resolution_hrs"
    ] = np.nan

    df_clean["has_resolution"] = df_clean["Resolution"].notna()
    df_clean["has_csat"] = df_clean["Customer Satisfaction Rating"].notna()

    # Clean combined text (replace {product_purchased} with actual Product Purchased)
    df_clean["combined_raw_text"] = (
        df_clean["Ticket Subject"].fillna("")
        + " . "
        + df_clean["Ticket Description"].fillna("")
    )
    print(f"\n[3] Preprocessing {len(df_clean):,} deduplicated tickets with NLTK...")
    df_clean["processed_text"] = preprocess_series(
        df_clean["combined_raw_text"], df_clean["Product Purchased"]
    )
    df_clean["desc_only_processed"] = preprocess_series(
        df_clean["Ticket Description"].fillna(""), df_clean["Product Purchased"]
    )

    # Map Priority to 3-level & Subject to clean Business Category
    df_clean["Priority_3"] = df_clean["Ticket Priority"].apply(map_kaggle_priority_3)
    df_clean["Business_Category"] = (
        df_clean["Ticket Subject"].map(SUBJECT_TO_BUSINESS_CATEGORY).fillna("Product & Delivery Inquiry")
    )

    # Apply transparent Hybrid Priority Engine to every ticket for operations insight
    hyb_res = [
        predict_priority(txt, cat, ch)
        for txt, cat, ch in zip(
            df_clean["combined_raw_text"],
            df_clean["Business_Category"],
            df_clean["Ticket Channel"],
        )
    ]
    df_clean["rule_priority"] = [r.priority for r in hyb_res]
    df_clean["rule_priority_score"] = [r.score for r in hyb_res]
    df_clean["rule_is_critical"] = [r.is_critical for r in hyb_res]
    df_clean["routing_team"] = [r.routing_team for r in hyb_res]
    df_clean["sla_target"] = [r.sla_first_response for r in hyb_res]

    # Save cleaned dataset
    clean_out = DATA_DIR / "cleaned_tickets.csv"
    df_clean.to_csv(clean_out, index=False)
    print(f"    Saved cleaned dataset -> {clean_out} ({len(df_clean):,} rows)")

    # ── STEP 4: Model Suite A — Raw Kaggle Label Benchmark ────────────────
    print("\n[4] Training Model Suite A: Raw Kaggle Label Benchmark...")
    raw_type_tfidf = evaluate_suite(
        df_clean["processed_text"],
        df_clean["Ticket Type"],
        vectorizer_type="tfidf",
        max_features=3000,
        run_cv=False,
        sub_df_raw_texts=df_clean["combined_raw_text"],
    )
    raw_type_bow = evaluate_suite(
        df_clean["processed_text"],
        df_clean["Ticket Type"],
        vectorizer_type="bow",
        max_features=3000,
        run_cv=False,
    )
    raw_prio4_tfidf = evaluate_suite(
        df_clean["processed_text"],
        df_clean["Ticket Priority"],
        vectorizer_type="tfidf",
        max_features=3000,
        run_cv=False,
    )
    raw_prio3_tfidf = evaluate_suite(
        df_clean["processed_text"],
        df_clean["Priority_3"],
        vectorizer_type="tfidf",
        max_features=3000,
        run_cv=False,
    )

    # Save raw LogReg pipeline for side-by-side comparison in Streamlit UI
    raw_type_model_pipe = Pipeline(
        [
            ("vectorizer", TfidfVectorizer(max_features=3500, ngram_range=(1, 2), sublinear_tf=True)),
            ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    raw_type_model_pipe.fit(df_clean["processed_text"], df_clean["Ticket Type"])
    joblib.dump(raw_type_model_pipe, MODELS_DIR / "raw_type_model.joblib")

    # Pop private pipe objects before JSON serialization
    raw_type_tfidf.pop("_best_pipe", None)
    raw_type_bow.pop("_best_pipe", None)
    raw_prio4_tfidf.pop("_best_pipe", None)
    raw_prio3_tfidf.pop("_best_pipe", None)

    print(
        f"    Raw Ticket Type (5-class, TF-IDF) best={raw_type_tfidf['best_model']} "
        f"acc={raw_type_tfidf['models'][raw_type_tfidf['best_model']]['accuracy']:.4f} "
        f"(majority baseline={raw_type_tfidf['majority_baseline']:.4f})"
    )
    print(
        f"    Raw Priority (4-class, TF-IDF)    best={raw_prio4_tfidf['best_model']} "
        f"acc={raw_prio4_tfidf['models'][raw_prio4_tfidf['best_model']]['accuracy']:.4f} "
        f"(majority baseline={raw_prio4_tfidf['majority_baseline']:.4f})"
    )
    print(
        f"    Raw Priority (3-class, TF-IDF)    best={raw_prio3_tfidf['best_model']} "
        f"acc={raw_prio3_tfidf['models'][raw_prio3_tfidf['best_model']]['accuracy']:.4f} "
        f"(majority baseline={raw_prio3_tfidf['majority_baseline']:.4f})"
    )

    raw_metrics = {
        "dataset_audit": {
            "raw_rows": int(raw_shape[0]),
            "raw_cols": int(raw_shape[1]),
            "columns": list(df_raw.columns),
            "missing_counts": {k: int(v) for k, v in raw_missing.items()},
            "missing_by_status": missing_by_status,
            "full_row_duplicates": full_dups,
            "subject_desc_duplicates": text_pair_dups,
            "description_only_duplicates": desc_dups,
            "cleaned_rows": int(len(df_clean)),
            "rows_removed_dedup": int(raw_shape[0] - len(df_clean)),
            "placeholder_rows": placeholder_count,
            "ticket_type_counts": df_raw["Ticket Type"].value_counts().to_dict(),
            "ticket_priority_counts": df_raw["Ticket Priority"].value_counts().to_dict(),
            "priority_3_counts": df_clean["Priority_3"].value_counts().to_dict(),
            "rule_priority_counts": df_clean["rule_priority"].value_counts().to_dict(),
            "business_category_counts": df_clean["Business_Category"].value_counts().to_dict(),
            "signal_tests": signal_tests,
        },
        "raw_ticket_type_tfidf": raw_type_tfidf,
        "raw_ticket_type_bow": raw_type_bow,
        "raw_priority_4_tfidf": raw_prio4_tfidf,
        "raw_priority_3_tfidf": raw_prio3_tfidf,
    }
    with open(MODELS_DIR / "raw_benchmark_metrics.json", "w", encoding="utf-8") as f:
        json.dump(raw_metrics, f, indent=2)

    # ── STEP 5: Model Suite B — Operational Semantic Category Classifier ──
    print("\n[5] Training Model Suite B: Operational Semantic Category Classifier...")
    sem_df = build_semantic_corpus()
    sem_df["processed_text"] = preprocess_series(sem_df["text"])

    sem_tfidf = evaluate_suite(
        sem_df["processed_text"],
        sem_df["category"],
        vectorizer_type="tfidf",
        max_features=3000,
        ngram_range=(1, 2),
        test_size=0.2,
        run_cv=True,
        cv_folds=5,
        sub_df_raw_texts=sem_df["text"],
    )
    sem_bow = evaluate_suite(
        sem_df["processed_text"],
        sem_df["category"],
        vectorizer_type="bow",
        max_features=3000,
        ngram_range=(1, 2),
        test_size=0.2,
        run_cv=True,
        cv_folds=5,
    )
    sem_tfidf.pop("_best_pipe", None)
    sem_bow.pop("_best_pipe", None)

    best_sem_name = sem_tfidf["best_model"]
    best_sem_stats = sem_tfidf["models"][best_sem_name]
    print(
        f"    Semantic Category (5-class, TF-IDF) best={best_sem_name} | "
        f"Holdout Acc={best_sem_stats['accuracy']:.4f} | "
        f"Holdout F1={best_sem_stats['f1_weighted']:.4f} | "
        f"5-Fold CV F1={best_sem_stats['cv_f1_mean']:.4f} (+/- {best_sem_stats['cv_f1_std']:.4f})"
    )

    # Fit production pipeline on full semantic corpus for live inference
    # (Metrics above remain strictly from unseen 5-fold CV & 20% holdout split!)
    prod_clf = make_classifiers()[best_sem_name]
    prod_pipe = Pipeline(
        [
            ("vectorizer", TfidfVectorizer(max_features=3000, ngram_range=(1, 2), sublinear_tf=True)),
            ("classifier", prod_clf),
        ]
    )
    prod_pipe.fit(sem_df["processed_text"], sem_df["category"])
    joblib.dump(prod_pipe, MODELS_DIR / "semantic_category_model.joblib")

    # Fit an interpretable LogReg pipeline purely to extract top feature weights per class
    explain_pipe = Pipeline(
        [
            ("vectorizer", TfidfVectorizer(max_features=3000, ngram_range=(1, 2), sublinear_tf=True)),
            ("classifier", LogisticRegression(max_iter=1000, C=1.5, random_state=42)),
        ]
    )
    explain_pipe.fit(sem_df["processed_text"], sem_df["category"])
    top_terms = extract_top_features_logreg(explain_pipe, top_k=10)

    sem_metrics = {
        "corpus_size": int(len(sem_df)),
        "category_counts": sem_df["category"].value_counts().to_dict(),
        "tfidf_benchmark": sem_tfidf,
        "bow_benchmark": sem_bow,
        "top_terms_per_category": top_terms,
        "note": (
            "Holdout & 5-fold CV scores are computed strictly on unseen splits. "
            "The saved production model is refit on the full 300-ticket semantic corpus "
            "so live user inputs benefit from every vocabulary pattern."
        ),
    }
    with open(MODELS_DIR / "semantic_metrics.json", "w", encoding="utf-8") as f:
        json.dump(sem_metrics, f, indent=2)

    elapsed = time.time() - t0
    print(f"\nDone in {elapsed:.1f}s! All artifacts saved under data/ and models/.")


if __name__ == "__main__":
    main()
