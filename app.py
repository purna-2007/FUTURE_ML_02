"""
Future Interns ML Task 2 (2026) — Support Ticket Classification & Prioritization
Interactive SaaS Decision-Support Dashboard built with Streamlit, NLTK & Scikit-learn.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from html import escape
from pathlib import Path
from typing import Any, Dict, List

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.nlp_utils import (
    STOPWORDS_BACKEND,
    TOKENIZER_BACKEND,
    preprocess_series,
    preprocess_text,
    preprocess_with_steps,
)
from src.priority_engine import SLA_TARGETS, predict_priority

DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SupportLens AI · Ticket Classification & Priority",
    page_icon="🎫",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Styling (Clean Modern SaaS Aesthetic) ─────────────────────────────────────
st.markdown(
    """
    <style>
    /* Global layout polish */
    .block-container {
        padding-top: 4rem;
        padding-bottom: 3rem;
        max-width: 1280px;
    }
    /* Sidebar */
    [data-testid="stSidebar"] {
        background: #FFFFFF;
        border-right: 1px solid #E2E8F0;
    }
    /* Typography */
    .hero-title {
        font-size: clamp(1.7rem, 3vw, 2.25rem);
        font-weight: 800;
        color: #0F172A;
        letter-spacing: -0.025em;
        margin-bottom: 0.4rem;
        line-height: 1.2;
    }
    .hero-sub {
        font-size: 0.95rem;
        color: #475569;
        margin-bottom: 1.5rem;
        line-height: 1.6;
    }
    .brand-pill {
        display: inline-block;
        background: #EEF2FF;
        color: #4338CA;
        border: 1px solid #C7D2FE;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        padding: 3px 10px;
        border-radius: 999px;
        margin-bottom: 0.55rem;
    }
    /* KPI Cards */
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1rem 1.15rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        height: 100%;
    }
    .kpi-label {
        font-size: 0.76rem;
        font-weight: 600;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 0.35rem;
    }
    .kpi-value {
        font-size: 1.55rem;
        font-weight: 800;
        color: #0F172A;
        line-height: 1.15;
    }
    .kpi-sub {
        font-size: 0.78rem;
        color: #64748B;
        margin-top: 0.3rem;
    }
    /* Result Triage Card */
    .triage-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 16px;
        padding: 1.25rem 1.4rem;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.05);
        margin-bottom: 1rem;
    }
    .badge {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        font-size: 0.80rem;
        font-weight: 700;
        padding: 4px 12px;
        border-radius: 999px;
        letter-spacing: 0.02em;
    }
    .badge-high { background: #FEE2E2; color: #B91C1C; border: 1px solid #FECACA; }
    .badge-critical { background: #991B1B; color: #FFFFFF; }
    .badge-medium { background: #FEF3C7; color: #B45309; border: 1px solid #FDE68A; }
    .badge-low { background: #D1FAE5; color: #047857; border: 1px solid #A7F3D0; }
    .badge-cat { background: #EEF2FF; color: #3730A3; border: 1px solid #C7D2FE; }
    /* Info callout */
    .insight-box {
        background: #EEF2FF;
        border-left: 4px solid #4F46E5;
        border-radius: 10px;
        padding: 0.85rem 1.1rem;
        color: #1E293B;
        font-size: 0.90rem;
        margin: 0.6rem 0 1rem 0;
    }
    .warn-box {
        background: #FFFBEB;
        border-left: 4px solid #D97706;
        border-radius: 10px;
        padding: 0.85rem 1.1rem;
        color: #1E293B;
        font-size: 0.90rem;
        margin: 0.6rem 0 1rem 0;
    }
    .good-box {
        background: #ECFDF5;
        border-left: 4px solid #059669;
        border-radius: 10px;
        padding: 0.85rem 1.1rem;
        color: #1E293B;
        font-size: 0.90rem;
        margin: 0.6rem 0 1rem 0;
    }
    /* Score bar */
    .score-track {
        width: 100%;
        height: 10px;
        background: #E2E8F0;
        border-radius: 999px;
        overflow: hidden;
        margin-top: 6px;
    }
    .score-fill {
        height: 100%;
        border-radius: 999px;
    }
    /* Step card */
    .step-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.6rem;
    }
    .step-tag {
        font-size: 0.72rem;
        font-weight: 700;
        color: #4F46E5;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    /* Token chip */
    .token-chip {
        display: inline-block;
        background: #F1F5F9;
        color: #0F172A;
        border: 1px solid #CBD5E1;
        border-radius: 6px;
        padding: 2px 8px;
        font-size: 0.78rem;
        margin: 2px 3px 2px 0;
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }
    .token-chip-stem {
        background: #EEF2FF;
        color: #3730A3;
        border-color: #C7D2FE;
    }
    /* Checklist table polish */
    .section-title {
        font-size: 1.15rem;
        font-weight: 700;
        color: #0F172A;
        margin: 1rem 0 0.45rem 0;
    }
    div[data-testid="stTabs"] button {
        font-weight: 600;
    }
    div[data-testid="stRadio"] label,
    div[data-testid="stSelectbox"] label,
    div[data-testid="stTextArea"] label {
        font-weight: 600;
        color: #334155;
    }
    div[data-testid="stButton"] > button {
        min-height: 2.7rem;
        border-radius: 10px;
        font-weight: 600;
    }
    div[data-testid="stButton"] > button[kind="primary"] {
        box-shadow: 0 3px 10px rgba(79, 70, 229, 0.18);
    }
    @media (max-width: 800px) {
        .block-container {
            padding-top: 3.5rem;
            padding-bottom: 2rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Palette Constants ─────────────────────────────────────────────────────────
INDIGO = "#4F46E5"
SKY = "#0EA5E9"
EMERALD = "#10B981"
AMBER = "#F59E0B"
RED = "#EF4444"
SLATE = "#64748B"
CAT_COLORS = [INDIGO, SKY, EMERALD, AMBER, "#8B5CF6"]
PRIO_COLOR_MAP = {"High": "#DC2626", "Medium": "#D97706", "Low": "#059669", "Critical": "#991B1B"}

plt.rcParams.update(
    {
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.8,
        "axes.titleweight": "bold",
        "axes.titlesize": 11,
        "axes.labelcolor": "#334155",
        "xtick.color": "#475569",
        "ytick.color": "#475569",
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "font.family": "sans-serif",
    }
)


# ── Cached Loaders ────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_raw_df() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "customer_support_tickets.csv")


@st.cache_data(show_spinner=False)
def load_clean_df() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "cleaned_tickets.csv")
    for c in ["Date of Purchase", "First Response Time", "Time to Resolution"]:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce")
    return df


@st.cache_data(show_spinner=False)
def load_metrics() -> tuple[Dict[str, Any], Dict[str, Any]]:
    with open(MODELS_DIR / "raw_benchmark_metrics.json", "r", encoding="utf-8") as f:
        raw_m = json.load(f)
    with open(MODELS_DIR / "semantic_metrics.json", "r", encoding="utf-8") as f:
        sem_m = json.load(f)
    return raw_m, sem_m


@st.cache_resource(show_spinner=False)
def load_models():
    sem_model = joblib.load(MODELS_DIR / "semantic_category_model.joblib")
    raw_model = joblib.load(MODELS_DIR / "raw_type_model.joblib")
    return sem_model, raw_model


# Check artifacts exist
if not (MODELS_DIR / "semantic_category_model.joblib").exists():
    st.error(
        "Model artifacts not found! Run `python src/train_pipeline.py` first to generate models and metrics."
    )
    st.stop()

raw_metrics, sem_metrics = load_metrics()
sem_model, raw_model = load_models()
df_clean = load_clean_df()
df_raw = load_raw_df()


# ── Reusable UI Helpers ───────────────────────────────────────────────────────
def render_header(pill: str, title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="brand-pill">{pill}</div>
        <div class="hero-title">{title}</div>
        <div class="hero-sub">{subtitle}</div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi(label: str, value: str, sub: str = "") -> None:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def predict_single(text: str, channel: str | None, model_mode: str) -> Dict[str, Any]:
    """Run NLP preprocessing + Category ML + Explainable Priority Engine."""
    steps = preprocess_with_steps(text)
    proc = steps["final_text"]
    model = sem_model if model_mode == "semantic" else raw_model

    classes = list(model.classes_)
    probs = model.predict_proba([proc])[0]
    best_idx = int(np.argmax(probs))
    pred_cat = str(classes[best_idx])
    confidence = float(probs[best_idx])
    prob_df = (
        pd.DataFrame({"Category": classes, "Probability": probs})
        .sort_values("Probability", ascending=True)
        .reset_index(drop=True)
    )

    prio = predict_priority(text, category=pred_cat, channel=channel)
    return {
        "category": pred_cat,
        "confidence": confidence,
        "prob_df": prob_df,
        "priority": prio,
        "nlp_steps": steps,
    }


def make_confusion_matrix_fig(cm: List[List[int]], classes: List[str], title: str):
    arr = np.array(cm)
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    short_labels = [c.replace(" & ", " &\n").replace("Subscription", "Sub.") for c in classes]
    sns.heatmap(
        arr,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=short_labels,
        yticklabels=short_labels,
        linewidths=0.6,
        linecolor="#E2E8F0",
        ax=ax,
        annot_kws={"size": 10, "weight": "bold"},
    )
    ax.set_xlabel("Predicted Category", fontsize=9.5, labelpad=8)
    ax.set_ylabel("Actual Category", fontsize=9.5, labelpad=8)
    ax.set_title(title, pad=12, fontsize=11, color="#0F172A")
    plt.xticks(rotation=22, ha="right", fontsize=8.5)
    plt.yticks(rotation=0, fontsize=8.5)
    fig.tight_layout()
    return fig


def make_barh_fig(labels: List[str], values: List[float], title: str, color=INDIGO, fmt="{:.0f}", xlabel=""):
    fig, ax = plt.subplots(figsize=(6.0, max(3.2, 0.42 * len(labels) + 1.1)))
    colors = color if isinstance(color, list) else [color] * len(labels)
    bars = ax.barh(labels, values, color=colors, height=0.62, edgecolor="none")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#CBD5E1")
    ax.set_axisbelow(True)
    max_v = max(values) if values else 1
    ax.set_xlim(0, max_v * 1.18 if max_v > 0 else 1)
    for bar, val in zip(bars, values):
        ax.text(
            val + max_v * 0.02,
            bar.get_y() + bar.get_height() / 2,
            fmt.format(val),
            va="center",
            fontsize=8.8,
            fontweight="bold",
            color="#1E293B",
        )
    ax.set_title(title, loc="left", pad=10, color="#0F172A")
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=8.8)
    fig.tight_layout()
    return fig


# ── Sidebar Navigation ────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        """
        <div style="padding: 0.2rem 0 0.9rem 0; border-bottom: 1px solid #E2E8F0; margin-bottom: 0.8rem;">
            <div style="font-size:1.25rem; font-weight:800; color:#0F172A;">🎫 SupportLens AI</div>
            <div style="font-size:0.78rem; color:#64748B;">Future Interns · ML Task 2 (2026)</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    page = st.selectbox(
        "Navigation",
        [
            "🎫 Classify",
            "📦 Batch triage",
            "📊 Analytics",
            "🧹 Data preparation",
            "📈 Model quality",
            "ℹ️ How it works",
        ],
    )

    st.markdown("---")
    audit = raw_metrics["dataset_audit"]
    st.markdown(
        f"""
        <div style="font-size:0.82rem; color:#475569; line-height:1.7;">
            <b>Support ticket dataset</b><br/>
            {audit['cleaned_rows']:,} cleaned tickets<br/>
            <span style="color:#64748B;">Classification model ready</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1: LIVE TICKET CLASSIFIER
# ══════════════════════════════════════════════════════════════════════════════
if page == "🎫 Classify":
    render_header(
        "AI Triage & Priority Decision Engine",
        "Turn customer messages into clear next steps",
        "Enter a support message to see its category, urgency, response target, and recommended team.",
    )

    EXAMPLES = {
        "💳 Billing issue": (
            "I was double charged on my credit card this morning for my monthly subscription! I contacted support multiple times and still haven't received my refund. Please fix this urgently.",
            "Chat",
        ),
        "🔥 Service outage": (
            "Production outage — our entire team is blocked and getting a 500 Internal Server Error every time we open the dashboard. Data loss risk, need help ASAP!",
            "Phone",
        ),
        "🔒 Account access": (
            "Help! Someone changed my account email and I am completely locked out of my account. Unrecognized login from another country — freeze my account immediately!",
            "Email",
        ),
    }

    if "ticket_text" not in st.session_state:
        st.session_state["ticket_text"] = ""
    if "ticket_channel" not in st.session_state:
        st.session_state["ticket_channel"] = "Chat"

    st.caption("Need a starting point? Choose a sample message.")
    ex_cols = st.columns(len(EXAMPLES))
    for col, (lbl, (txt, ch)) in zip(ex_cols, EXAMPLES.items()):
        if col.button(lbl, width="stretch"):
            st.session_state["ticket_text"] = txt
            st.session_state["ticket_channel"] = ch

    left, right = st.columns([1.35, 1.0], gap="large")

    with left:
        user_text = st.text_area(
            "Customer message",
            value=st.session_state["ticket_text"],
            height=150,
            placeholder="Paste a customer email, chat message, or complaint...",
        )
        c1, c2 = st.columns([1, 1.35])
        with c1:
            ch_options = ["Email", "Chat", "Phone", "Social media"]
            channel = st.selectbox(
                "Incoming Channel",
                ch_options,
                index=ch_options.index(st.session_state["ticket_channel"]),
            )
        with c2:
            st.caption("The message is categorized using the support-intent model.")

        classify_clicked = st.button("Classify ticket", type="primary", width="stretch")

    if classify_clicked:
        if user_text.strip():
            st.session_state["classification_result"] = {
                "text": user_text,
                "channel": channel,
                "result": predict_single(user_text, channel, "semantic"),
            }
        else:
            st.session_state.pop("classification_result", None)

    saved_result = st.session_state.get("classification_result")
    result_is_current = (
        saved_result is not None
        and saved_result["text"] == user_text
        and saved_result["channel"] == channel
    )

    if result_is_current:
        res = saved_result["result"]
        prio = res["priority"]
        badge_cls = {
            "High": "badge-high",
            "Medium": "badge-medium",
            "Low": "badge-low",
        }[prio.priority]
        score_color = SLA_TARGETS[prio.priority]["color"]

        with right:
            esc_html = (
                '<span class="badge badge-critical">🚨 CRITICAL ESCALATION</span>'
                if prio.is_critical
                else ""
            )
            st.markdown(
                f"""
                <div class="triage-card">
                    <div style="font-size:0.75rem; font-weight:700; color:#64748B; text-transform:uppercase; letter-spacing:0.05em; margin-bottom:0.55rem;">
                        Automated Triage Decision
                    </div>
                    <div style="display:flex; flex-wrap:wrap; gap:8px; margin-bottom:0.9rem;">
                        <span class="badge badge-cat">📂 {res['category']}</span>
                        <span class="badge {badge_cls}">● {prio.priority.upper()} PRIORITY</span>
                        {esc_html}
                    </div>
                    <div style="display:grid; grid-template-columns:1fr 1fr; gap:12px; margin-bottom:0.9rem;">
                        <div style="background:#F8FAFC; border:1px solid #E2E8F0; border-radius:10px; padding:0.65rem 0.8rem;">
                            <div style="font-size:0.70rem; color:#64748B; font-weight:700; text-transform:uppercase;">Model Confidence</div>
                            <div style="font-size:1.3rem; font-weight:800; color:#0F172A;">{res['confidence']*100:.1f}%</div>
                        </div>
                        <div style="background:#F8FAFC; border:1px solid #E2E8F0; border-radius:10px; padding:0.65rem 0.8rem;">
                            <div style="font-size:0.70rem; color:#64748B; font-weight:700; text-transform:uppercase;">Urgency Score</div>
                            <div style="font-size:1.3rem; font-weight:800; color:{score_color};">{prio.score}<span style="font-size:0.85rem; color:#94A3B8;"> / 100</span></div>
                            <div class="score-track"><div class="score-fill" style="width:{prio.score}%; background:{score_color};"></div></div>
                        </div>
                    </div>
                    <div style="font-size:0.86rem; color:#1E293B; line-height:1.6; border-top:1px solid #E2E8F0; padding-top:0.75rem;">
                        <b>🎯 Routing Team:</b> {prio.routing_team}<br/>
                        <b>⏱️ SLA First Response:</b> <code>{prio.sla_first_response}</code> &nbsp;|&nbsp; <b>Resolution:</b> <code>{prio.sla_resolution}</code><br/>
                        <b>📋 Action Playbook:</b> {prio.recommended_action}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        t1, t2 = st.tabs(
            ["Category confidence", "Why this priority?"]
        )
        with t1:
            p_df = res["prob_df"]
            colors = [INDIGO if c == res["category"] else "#CBD5E1" for c in p_df["Category"]]
            fig = make_barh_fig(
                p_df["Category"].tolist(),
                (p_df["Probability"] * 100).tolist(),
                "Predicted Class Probability Distribution (%)",
                color=colors,
                fmt="{:.1f}%",
                xlabel="Probability (%)",
            )
            st.pyplot(fig, width="content")
            plt.close(fig)

        with t2:
            if prio.reasons:
                r_rows = [
                    {
                        "Decision Factor": r["factor"],
                        "Signal Bucket": r["bucket"],
                        "Score Impact": f"+{r['weight']}" if r["weight"] >= 0 else str(r["weight"]),
                        "Matched Triggers": ", ".join(r["matches"]) if r["matches"] else "—",
                    }
                    for r in prio.reasons
                ]
                st.dataframe(pd.DataFrame(r_rows), width="stretch", hide_index=True)
            st.caption(
                "Priority is based on urgency signals in the message: Low (0–25), Medium (26–49), High (50–74), and critical escalation (75+)."
            )

        with st.expander("How the message is prepared"):
            steps = res["nlp_steps"]
            sc1, sc2, sc3, sc4 = st.columns(4)
            sc1.metric("Raw Words", steps["raw_word_count"])
            sc2.metric("Tokens Extracted", steps["token_count"])
            sc3.metric("Stopwords Removed", steps["stopwords_removed"])
            sc4.metric("Final Stemmed Tokens", steps["final_token_count"])

            st.markdown(
                f"""
                <div class="step-card"><div class="step-tag">Step 1 · Original message</div>{escape(steps['raw'])}</div>
                <div class="step-card"><div class="step-tag">Step 2 · Cleaned text</div><code>{escape(steps['cleaned_no_punct'])}</code></div>
                """,
                unsafe_allow_html=True,
            )
            tok_html = "".join(f'<span class="token-chip">{escape(t)}</span>' for t in steps["tokens_no_stopwords"])
            stem_html = "".join(f'<span class="token-chip token-chip-stem">{escape(t)}</span>' for t in steps["stemmed_tokens"])
            st.markdown(
                f"""
                <div class="step-card"><div class="step-tag">Step 3 · Tokenized & Stopwords Removed ({STOPWORDS_BACKEND})</div><div style="margin-top:4px;">{tok_html or '<em>No tokens remaining</em>'}</div></div>
                <div class="step-card"><div class="step-tag">Step 4 · Porter Stemmed Features → TF-IDF Input</div><div style="margin-top:4px;">{stem_html or '<em>No tokens remaining</em>'}</div></div>
                """,
                unsafe_allow_html=True,
            )
    else:
        with right:
            st.info("Enter a customer message and select **Classify ticket** to see the recommended category and next steps.")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2: BATCH CSV TRIAGE
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📦 Batch triage":
    render_header(
        "Bulk Support Queue Automation",
        "Batch Ticket CSV Classification & Prioritization",
        "Upload any CSV of incoming customer tickets — or run on a sample from your uploaded Kaggle dataset — and export a fully categorized, priority-scored queue with SLA targets.",
    )

    col_up, col_opt = st.columns([1.4, 1])
    with col_up:
        uploaded = st.file_uploader("Upload a Ticket CSV file", type=["csv"])
    with col_opt:
        use_sample = st.checkbox(
            "Use 50-ticket sample from `customer_support_tickets.csv`",
            value=(uploaded is None),
        )
        max_rows = st.slider("Max rows to classify", 10, 500, 50, step=10)

    source_df = None
    if uploaded is not None:
        source_df = pd.read_csv(uploaded)
        st.success(f"Uploaded CSV loaded: **{len(source_df):,} rows × {source_df.shape[1]} columns**.")
    elif use_sample:
        source_df = df_clean[["Ticket ID", "Ticket Subject", "Ticket Description", "Ticket Channel", "Product Purchased"]].head(max_rows).copy()
        source_df["Ticket Text"] = (
            source_df["Ticket Subject"].fillna("") + " — " + source_df["Ticket Description"].fillna("")
        )

    if source_df is not None:
        text_cols = [c for c in source_df.columns if source_df[c].dtype == "object"]
        default_col = "Ticket Text" if "Ticket Text" in text_cols else (
            "Ticket Description" if "Ticket Description" in text_cols else text_cols[0]
        )
        selected_text_col = st.selectbox("Select text column to classify", text_cols, index=text_cols.index(default_col))
        channel_col = st.selectbox(
            "Optional channel column",
            ["None"] + [c for c in source_df.columns if "channel" in c.lower()],
        )

        if st.button("⚡ Run Batch Classification", type="primary"):
            batch_df = source_df.head(max_rows).copy()
            with st.spinner(f"Classifying {len(batch_df):,} tickets..."):
                processed = preprocess_series(batch_df[selected_text_col].fillna("").astype(str))
                preds = sem_model.predict(processed)
                probs = sem_model.predict_proba(processed)
                confs = np.max(probs, axis=1)

                ch_vals = (
                    batch_df[channel_col].fillna("Email").astype(str).tolist()
                    if channel_col != "None"
                    else [None] * len(batch_df)
                )
                prios = [
                    predict_priority(txt, cat, ch)
                    for txt, cat, ch in zip(
                        batch_df[selected_text_col].fillna("").astype(str), preds, ch_vals
                    )
                ]

                batch_df["Predicted Category"] = preds
                batch_df["Confidence (%)"] = np.round(confs * 100, 1)
                batch_df["Priority"] = [p.priority for p in prios]
                batch_df["Priority Score"] = [p.score for p in prios]
                batch_df["Critical Escalation"] = ["Yes" if p.is_critical else "No" for p in prios]
                batch_df["SLA Target"] = [p.sla_first_response for p in prios]
                batch_df["Routing Team"] = [p.routing_team for p in prios]
                batch_df["Matched Triggers"] = [", ".join(p.matched_keywords[:4]) for p in prios]
                st.session_state["batch_result"] = batch_df

    if "batch_result" in st.session_state:
        res_df = st.session_state["batch_result"]
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi("Tickets Triaged", f"{len(res_df):,}", "100% auto-routed")
        with k2:
            high_n = int((res_df["Priority"] == "High").sum())
            render_kpi("High Priority", f"{high_n}", f"{high_n/len(res_df)*100:.1f}% of batch")
        with k3:
            crit_n = int((res_df["Critical Escalation"] == "Yes").sum())
            render_kpi("Critical Alerts", f"{crit_n}", "Score ≥ 75 · <30 min SLA")
        with k4:
            render_kpi("Avg Confidence", f"{res_df['Confidence (%)'].mean():.1f}%", "Semantic TF-IDF model")

        st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
        fc1, fc2 = st.columns(2)
        with fc1:
            f_prio = st.multiselect("Filter Priority", ["High", "Medium", "Low"], default=["High", "Medium", "Low"])
        with fc2:
            cats = sorted(res_df["Predicted Category"].unique().tolist())
            f_cat = st.multiselect("Filter Category", cats, default=cats)

        filtered = res_df[res_df["Priority"].isin(f_prio) & res_df["Predicted Category"].isin(f_cat)]
        show_cols = [
            c
            for c in [
                "Ticket ID",
                "Predicted Category",
                "Confidence (%)",
                "Priority",
                "Priority Score",
                "Critical Escalation",
                "SLA Target",
                "Routing Team",
                "Matched Triggers",
                "Ticket Text",
                "Ticket Description",
            ]
            if c in filtered.columns
        ]
        st.dataframe(filtered[show_cols].sort_values("Priority Score", ascending=False), width="stretch", hide_index=True)

        csv_bytes = filtered.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download Classified & Prioritized CSV",
            data=csv_bytes,
            file_name="triaged_support_tickets.csv",
            mime="text/csv",
            type="primary",
        )


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3: SUPPORT ANALYTICS & ROI
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Analytics":
    render_header(
        "Executive Support Operations Dashboard",
        "Understand your support queue",
        "Explore ticket categories, urgency, response times, and estimated time savings.",
    )

    f1, f2, f3 = st.columns(3)
    with f1:
        sel_ch = st.multiselect(
            "Ticket Channel", sorted(df_clean["Ticket Channel"].unique()), default=sorted(df_clean["Ticket Channel"].unique())
        )
    with f2:
        sel_st = st.multiselect(
            "Ticket Status", sorted(df_clean["Ticket Status"].unique()), default=sorted(df_clean["Ticket Status"].unique())
        )
    with f3:
        sel_cat = st.multiselect(
            "Business Category (Subject-Mapped)",
            sorted(df_clean["Business_Category"].unique()),
            default=sorted(df_clean["Business_Category"].unique()),
        )

    fdf = df_clean[
        df_clean["Ticket Channel"].isin(sel_ch)
        & df_clean["Ticket Status"].isin(sel_st)
        & df_clean["Business_Category"].isin(sel_cat)
    ]

    if fdf.empty:
        st.warning("No tickets match the selected filters.")
        st.stop()

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi("Unique Tickets", f"{len(fdf):,}", f"From {len(df_raw):,} raw rows")
    with k2:
        high_share = (fdf["rule_priority"] == "High").mean() * 100
        render_kpi("High Priority (Engine)", f"{high_share:.1f}%", f"{int(fdf['rule_is_critical'].sum()):,} critical escalations")
    with k3:
        open_n = int((fdf["Ticket Status"] == "Open").sum())
        render_kpi("Open Backlog", f"{open_n:,}", f"{open_n/len(fdf)*100:.1f}% awaiting 1st reply")
    with k4:
        avg_res = fdf["purchase_to_resolution_hrs"].dropna().mean()
        render_kpi("Avg Resolution", f"{avg_res:.1f} hrs" if pd.notna(avg_res) else "N/A", "Closed tickets only")
    with k5:
        avg_csat = fdf["Customer Satisfaction Rating"].dropna().mean()
        render_kpi("Avg CSAT Rating", f"{avg_csat:.2f} / 5" if pd.notna(avg_csat) else "N/A", f"{int(fdf['Customer Satisfaction Rating'].notna().sum()):,} rated")

    st.markdown("<div style='height:0.75rem'></div>", unsafe_allow_html=True)

    r1c1, r1c2 = st.columns(2, gap="medium")
    with r1c1:
        vc = fdf["Business_Category"].value_counts().sort_values(ascending=True)
        fig = make_barh_fig(vc.index.tolist(), vc.values.tolist(), "Tickets by Business Category", color=INDIGO)
        st.pyplot(fig, width="stretch")
        plt.close(fig)
    with r1c2:
        pr = fdf["rule_priority"].value_counts().reindex(["Low", "Medium", "High"], fill_value=0)
        fig = make_barh_fig(
            pr.index.tolist(),
            pr.values.tolist(),
            "Priority Distribution (Hybrid Rule Engine)",
            color=[PRIO_COLOR_MAP[p] for p in pr.index],
        )
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    r2c1, r2c2 = st.columns(2, gap="medium")
    with r2c1:
        top_prod = fdf["Product Purchased"].value_counts().head(10).sort_values(ascending=True)
        fig = make_barh_fig(top_prod.index.tolist(), top_prod.values.tolist(), "Top 10 Products by Ticket Volume", color=SKY)
        st.pyplot(fig, width="stretch")
        plt.close(fig)
    with r2c2:
        ch_st = pd.crosstab(fdf["Ticket Channel"], fdf["Ticket Status"])
        fig, ax = plt.subplots(figsize=(6.0, 4.0))
        ch_st.plot(
            kind="bar",
            stacked=True,
            color=[EMERALD, RED, AMBER],
            ax=ax,
            edgecolor="#FFFFFF",
            linewidth=0.6,
        )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_title("Ticket Status Pipeline by Channel", loc="left", pad=10, color="#0F172A")
        ax.set_xlabel("")
        ax.set_ylabel("Tickets")
        plt.xticks(rotation=0)
        ax.legend(title="", frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.14))
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    st.markdown('<div class="section-title">💰 Support Operations ROI Calculator (Business Impact)</div>', unsafe_allow_html=True)
    st.caption("Estimate how much manual sorting time and cost this automated ticket triage system saves a real support team.")
    rc1, rc2, rc3 = st.columns(3)
    with rc1:
        daily_tickets = st.slider("Incoming tickets per day", 50, 5000, 500, step=50)
    with rc2:
        sec_per_ticket = st.slider("Manual triage time / ticket (sec)", 15, 180, 60, step=5)
    with rc3:
        hourly_cost = st.slider("Support agent cost (USD / hr)", 10, 80, 25, step=5)

    auto_rate = 0.85
    hours_saved_mo = (daily_tickets * 30 * sec_per_ticket * auto_rate) / 3600
    money_saved_mo = hours_saved_mo * hourly_cost
    fte_equiv = hours_saved_mo / 160

    m1, m2, m3 = st.columns(3)
    with m1:
        render_kpi("Agent Hours Saved / Month", f"{hours_saved_mo:,.0f} hrs", "Assuming 85% auto-triage rate")
    with m2:
        render_kpi("Estimated Cost Savings / Month", f"${money_saved_mo:,.0f}", f"${money_saved_mo*12:,.0f} annualized savings")
    with m3:
        render_kpi("FTE Capacity Unlocked", f"{fte_equiv:.1f} agents", "Shifted from sorting → solving")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4: DATA CLEANING & NLP AUDIT
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🧹 Data preparation":
    render_header(
        "Steps 1–4 · Exploration, Cleaning & NLTK Pipeline",
        "Dataset Quality Audit & NLP Preprocessing",
        "Pin-to-pin walkthrough of raw CSV loading, structural missingness discovery, duplicate removal, placeholder handling, and NLTK text normalization.",
    )

    audit = raw_metrics["dataset_audit"]
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi("Raw CSV Shape", f"{audit['raw_rows']:,} × {audit['raw_cols']}", "customer_support_tickets.csv")
    with k2:
        render_kpi("Duplicates Removed", f"{audit['rows_removed_dedup']}", f"{audit['full_row_duplicates']} full-row · {audit['subject_desc_duplicates']} text-pairs")
    with k3:
        render_kpi("Cleaned Dataset", f"{audit['cleaned_rows']:,}", "Unique (Subject + Description)")
    with k4:
        render_kpi("Template Placeholders", f"{audit['placeholder_rows']:,}", "100% had {product_purchased}")

    tab_a, tab_b, tab_c = st.tabs(
        ["🔍 Raw CSV & Missingness", "🧹 Cleaning & Before/After", "📈 Top Terms & Live NLTK Tester"]
    )
    with tab_a:
        st.markdown("**Sample Raw Tickets (first 10 rows):**")
        st.dataframe(
            df_raw[["Ticket ID", "Product Purchased", "Ticket Subject", "Ticket Type", "Ticket Priority", "Ticket Status", "Ticket Channel"]].head(10),
            width="stretch",
            hide_index=True,
        )

        mc1, mc2 = st.columns([1.05, 1.15], gap="large")
        with mc1:
            miss_s = pd.Series(audit["missing_counts"])
            miss_s = miss_s[miss_s > 0].sort_values(ascending=True)
            fig = make_barh_fig(miss_s.index.tolist(), miss_s.values.tolist(), "Missing Values by Column", color=AMBER)
            st.pyplot(fig, width="stretch")
            plt.close(fig)
        with mc2:
            st.markdown("**Structural Missingness Proof (by `Ticket Status`):**")
            miss_df = pd.DataFrame(audit["missing_by_status"]).T.reset_index().rename(columns={"index": "Ticket Status", "total": "Rows"})
            st.dataframe(miss_df, width="stretch", hide_index=True)
            st.markdown(
                '<div class="insight-box"><b>Key Data Insight:</b> Missing values are <b>NOT random errors</b> — they reflect ticket lifecycle! <code>Closed</code> tickets (2,769) have <b>zero</b> missing values; <code>Open</code> tickets (2,819) are missing all 4 post-response fields; <code>Pending</code> tickets (2,881) have a First Response Time but no resolution yet. Never blindly impute these with fake dates or ratings!</div>',
                unsafe_allow_html=True,
            )

    with tab_b:
        st.markdown("**Cleaning Operations Applied:**")
        clean_steps = pd.DataFrame(
            [
                ("1. Deduplication", "Checked full rows (0) and (Ticket Subject, Ticket Description) text pairs (144 duplicates). Kept first occurrence → 8,325 unique tickets."),
                ("2. Placeholder Cleaning", "Replaced `{product_purchased}` token (present in all 8,469 descriptions) with the actual `Product Purchased` name."),
                ("3. Missing Value Strategy", "Preserved NaT for unresolved timestamps so SLA math runs strictly on Closed tickets. Added boolean flags `has_resolution` & `has_csat`."),
                ("4. Target Alignment", "Mapped 4-level Kaggle priority (`Critical/High/Medium/Low`) → 3-level (`High/Medium/Low`) while retaining Critical Escalation tracking."),
                ("5. Text Normalization", f"Lowercased → stripped HTML/URLs/emails/version numbers/punctuation → tokenized ({TOKENIZER_BACKEND}) → removed stopwords ({STOPWORDS_BACKEND}, kept negation words like 'not', 'no') → Porter stemmed."),
            ],
            columns=["Step", "What We Did & Why"],
        )
        st.dataframe(clean_steps, width="stretch", hide_index=True)

        st.markdown("**Before vs. After NLTK Preprocessing (5 Real Tickets):**")
        comp = df_clean[["Ticket Subject", "Product Purchased", "Ticket Description", "processed_text"]].head(5).copy()
        comp.columns = ["Subject", "Product", "Raw Description (with placeholder)", "Cleaned & Stemmed Tokens"]
        st.dataframe(comp, width="stretch", hide_index=True)

    with tab_c:
        top_n = 15
        all_tokens = " ".join(df_clean["processed_text"].head(2000).tolist()).split()
        common = Counter(all_tokens).most_common(top_n)
        labels = [w for w, _ in common][::-1]
        vals = [c for _, c in common][::-1]
        fig = make_barh_fig(labels, vals, "Top 15 Stemmed Terms (First 2,000 Cleaned Tickets)", color=INDIGO)
        st.pyplot(fig, width="content")
        plt.close(fig)

        st.markdown("**Interactive NLTK Pipeline Tester:**")
        sample_in = st.text_input("Test any sentence through the exact same preprocessing function:", "I'm having an issue with the {product_purchased}! Error 500 — not turning on since yesterday. Please assist ASAP.")
        if sample_in:
            st.json(preprocess_with_steps(sample_in, product_name="Dell XPS"))


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 5: MODEL EVALUATION LAB
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📈 Model quality":
    render_header(
        "Steps 5–8 · Training, Comparison & Bonus Analysis",
        "Scikit-Learn Model Evaluation Lab",
        "Compare Logistic Regression, Linear SVM, Multinomial Naive Bayes, and Random Forest across both TF-IDF and Bag of Words — including Confusion Matrices, Class-wise Precision/Recall/F1, and our honest Raw Kaggle Signal Audit.",
    )

    tab_sem, tab_raw = st.tabs(
        ["🚀 Operational Semantic Model (Recommended)", "🔬 Raw Kaggle Benchmark & Signal Audit"]
    )

    # ── TAB 1: SEMANTIC MODEL ─────────────────────────────────────────────────
    with tab_sem:
        st.markdown(
            '<div class="good-box"><b>Why Two Evaluation Suites?</b> The Operational Semantic Classifier is trained on a clean, diverse, domain-aligned 300-ticket corpus (60 per category × 5 categories) so every ML feature maps to real customer intent. <b>Holdout test metrics & 5-fold Stratified CV scores are strictly computed on unseen splits.</b></div>',
            unsafe_allow_html=True,
        )

        vec_toggle = st.radio("Feature Extraction Method", ["TF-IDF (Unigrams + Bigrams)", "Bag of Words (CountVectorizer)"], horizontal=True)
        suite = sem_metrics["tfidf_benchmark"] if vec_toggle.startswith("TF-IDF") else sem_metrics["bow_benchmark"]

        rows = []
        for m_name, m_data in suite["models"].items():
            rows.append(
                {
                    "Model": f"⭐ {m_name}" if m_name == suite["best_model"] else m_name,
                    "Accuracy": f"{m_data['accuracy']*100:.1f}%",
                    "Precision (W)": f"{m_data['precision_weighted']*100:.1f}%",
                    "Recall (W)": f"{m_data['recall_weighted']*100:.1f}%",
                    "F1-Score (W)": f"{m_data['f1_weighted']*100:.1f}%",
                    "5-Fold CV F1": f"{m_data['cv_f1_mean']*100:.1f}% ± {m_data['cv_f1_std']*100:.1f}%",
                }
            )
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        st.caption(f"Train size: {suite['train_size']} · Unseen Test size: {suite['test_size']} · Majority baseline: {suite['majority_baseline']*100:.1f}%")

        # Grouped comparison bar chart (TF-IDF vs BoW CV F1)
        m_names = list(sem_metrics["tfidf_benchmark"]["models"].keys())
        tfidf_f1 = [sem_metrics["tfidf_benchmark"]["models"][m]["cv_f1_mean"] * 100 for m in m_names]
        bow_f1 = [sem_metrics["bow_benchmark"]["models"][m]["cv_f1_mean"] * 100 for m in m_names]

        c_chart, c_cm = st.columns([1.05, 1.0], gap="large")
        with c_chart:
            fig, ax = plt.subplots(figsize=(6.2, 4.4))
            x = np.arange(len(m_names))
            w = 0.35
            b1 = ax.bar(x - w / 2, tfidf_f1, w, label="TF-IDF (1,2-gram)", color=INDIGO)
            b2 = ax.bar(x + w / 2, bow_f1, w, label="Bag of Words", color=SKY)
            ax.set_xticks(x)
            ax.set_xticklabels([n.replace(" ", "\n") for n in m_names], fontsize=8.5)
            ax.set_ylim(0, 108)
            ax.set_ylabel("5-Fold CV Weighted F1 (%)")
            ax.set_title("TF-IDF vs Bag of Words (5-Fold CV F1)", loc="left", pad=10, color="#0F172A")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.grid(axis="y", linestyle="--", alpha=0.35, color="#CBD5E1")
            ax.set_axisbelow(True)
            for bars in (b1, b2):
                for bar in bars:
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 1.5,
                        f"{bar.get_height():.1f}",
                        ha="center",
                        fontsize=7.8,
                        fontweight="bold",
                        color="#1E293B",
                    )
            ax.legend(frameon=False, loc="lower right")
            fig.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)

        with c_cm:
            cm_model = st.selectbox("Inspect Confusion Matrix for Model:", m_names, index=m_names.index(suite["best_model"]))
            fig = make_confusion_matrix_fig(
                suite["models"][cm_model]["confusion_matrix"],
                suite["classes"],
                f"Confusion Matrix — {cm_model}",
            )
            st.pyplot(fig, width="stretch")
            plt.close(fig)

        st.markdown('<div class="section-title">Bonus: Class-Wise Performance Analysis</div>', unsafe_allow_html=True)
        cw_df = pd.DataFrame(suite["models"][cm_model]["class_metrics"])
        cw_df.columns = ["Category", "Precision", "Recall", "F1-Score", "Support"]
        for c in ["Precision", "Recall", "F1-Score"]:
            cw_df[c] = cw_df[c].map(lambda v: f"{v*100:.1f}%")
        st.dataframe(cw_df, width="stretch", hide_index=True)

        st.markdown('<div class="section-title">Top Discriminative TF-IDF Keywords per Category</div>', unsafe_allow_html=True)
        t_cols = st.columns(5)
        for col, (cat_name, terms) in zip(t_cols, sem_metrics["top_terms_per_category"].items()):
            with col:
                st.markdown(f"**{cat_name.split(' & ')[0]}**")
                chips = "".join(f'<span class="token-chip token-chip-stem">{t["term"]}</span>' for t in terms[:8])
                st.markdown(chips, unsafe_allow_html=True)

        st.markdown('<div class="section-title">Sample Unseen Holdout Predictions</div>', unsafe_allow_html=True)
        sp_df = pd.DataFrame(sem_metrics["tfidf_benchmark"]["sample_predictions"])
        sp_df["Result"] = sp_df["correct"].map(lambda x: "✅ Correct" if x else "❌ Missed")
        sp_df["Confidence"] = sp_df["confidence"].map(lambda x: f"{x*100:.1f}%" if x is not None else "—")
        st.dataframe(
            sp_df[["Result", "actual", "predicted", "Confidence", "text"]].rename(
                columns={"actual": "Actual", "predicted": "Predicted", "text": "Ticket Text"}
            ),
            width="stretch",
            hide_index=True,
        )

    # ── TAB 2: RAW KAGGLE BENCHMARK ───────────────────────────────────────────
    with tab_raw:
        st.markdown(
            '<div class="warn-box"><b>Critical Data Science Finding — Why Raw Kaggle Accuracy Matches Random Chance:</b> Statistical Chi-square independence tests confirm that the uploaded Kaggle dataset (<code>suraj520/customer-support-ticket-dataset</code>) was synthetically generated with <b>statistically independent random labels</b>. No ML model — not even deep transformers — can beat random chance when labels carry zero signal! Reporting this honestly instead of fabricating scores is best-practice ML engineering.</div>',
            unsafe_allow_html=True,
        )

        st.markdown("**Chi-Square & Cramér's V Statistical Independence Audit:**")
        sig_rows = []
        for pair, s in raw_metrics["dataset_audit"]["signal_tests"].items():
            sig_rows.append(
                {
                    "Column Pair Tested": pair,
                    "Chi-Square (χ²)": s["chi2"],
                    "Degrees of Freedom": s["dof"],
                    "p-value": s["p_value"],
                    "Cramér's V (0 = no link)": s["cramers_v"],
                    "Interpretation": "No significant relationship" if s["p_value"] > 0.05 else "Weak signal",
                }
            )
        st.dataframe(pd.DataFrame(sig_rows), width="stretch", hide_index=True)

        target_choice = st.selectbox(
            "Select Raw Kaggle Target Benchmark:",
            [
                "Ticket Type (5 classes · TF-IDF)",
                "Ticket Type (5 classes · Bag of Words)",
                "Ticket Priority (4 classes · TF-IDF)",
                "Priority Mapped to 3 Levels (Critical→High · TF-IDF)",
            ],
        )
        raw_map = {
            "Ticket Type (5 classes · TF-IDF)": raw_metrics["raw_ticket_type_tfidf"],
            "Ticket Type (5 classes · Bag of Words)": raw_metrics["raw_ticket_type_bow"],
            "Ticket Priority (4 classes · TF-IDF)": raw_metrics["raw_priority_4_tfidf"],
            "Priority Mapped to 3 Levels (Critical→High · TF-IDF)": raw_metrics["raw_priority_3_tfidf"],
        }
        rs = raw_map[target_choice]
        r_rows = []
        for m_name, m_data in rs["models"].items():
            r_rows.append(
                {
                    "Model": m_name,
                    "Accuracy": f"{m_data['accuracy']*100:.2f}%",
                    "Precision (W)": f"{m_data['precision_weighted']*100:.2f}%",
                    "Recall (W)": f"{m_data['recall_weighted']*100:.2f}%",
                    "F1-Score (W)": f"{m_data['f1_weighted']*100:.2f}%",
                    "vs Majority Baseline": f"{(m_data['accuracy'] - rs['majority_baseline'])*100:+.2f}%",
                }
            )
        st.dataframe(pd.DataFrame(r_rows), width="stretch", hide_index=True)
        st.caption(
            f"Train: {rs['train_size']:,} · Test: {rs['test_size']:,} · **Majority-Class Baseline: {rs['majority_baseline']*100:.2f}%**"
        )

        best_rm = rs["best_model"]
        fig = make_confusion_matrix_fig(
            rs["models"][best_rm]["confusion_matrix"],
            rs["classes"],
            f"Raw Kaggle Confusion Matrix — {best_rm} ({target_choice.split('·')[0].strip()})",
        )
        st.pyplot(fig, width="content")
        plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 6: PROJECT GUIDE & TASK CHECKLIST
# ══════════════════════════════════════════════════════════════════════════════
elif page == "ℹ️ How it works":
    render_header(
        "A practical guide to SupportLens AI",
        "How ticket triage works",
        "A clear overview of how the system helps support teams respond to the right issues first.",
    )

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown('<div class="section-title">🏢 How This Helps a Real Business</div>', unsafe_allow_html=True)
        st.markdown(
            """
            - **Faster First Response:** Critical billing failures, security lockouts, and outages are flagged in milliseconds with `< 30 min` or `< 1 hr` SLA targets instead of waiting behind general questions.
            - **Automatic Smart Routing:** Tickets go directly to *Payments Desk*, *Tier-2 Engineering*, *Identity & Security*, *Retention*, or *Customer Success* — eliminating manual sorting queues.
            - **Reduced Backlog & Burnout:** Support agents spend time **solving problems** instead of reading and tagging tickets manually.
            - **Auditable Decisions:** Every priority score shows the *exact words and risk factors* that triggered it — so managers can tune thresholds anytime.
            """
        )
    with c2:
        st.markdown('<div class="section-title">⚙️ How Priority Is Decided</div>', unsafe_allow_html=True)
        st.markdown(
            """
            Every ticket receives a transparent **0–100 Urgency Score**:
            1. **Base Category Risk:** Account (`+24`), Technical (`+22`), Billing (`+20`), Cancellation (`+16`), General Inquiry (`+8`).
            2. **Weighted Signal Rules:**
               - Security / Data loss / Fraud: `+38`
               - Outage / Blocker / Crash: `+32`
               - Urgent / ASAP / Emergency: `+30`
               - Double charge / Payment failure: `+28`
               - Repeat contact / Unresolved: `+22`
               - General question / No rush: `-10 to -12`
            3. **Channel & Emphasis:** Phone (`+6`), Social (`+5`), Chat (`+4`), multiple `!` (`+6`).
            4. **SLA Tier Mapping:** `0–25` **Low** (`<24h`) · `26–49` **Medium** (`<4h`) · `50–74` **High** (`<1h`) · `75–100` **High + Critical Escalation** (`<30m`).
            """
        )

