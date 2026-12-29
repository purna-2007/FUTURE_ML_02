"""Generate and execute Support_Ticket_Classification.ipynb programmatically."""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf

NB_PATH = Path(__file__).resolve().parent / "Support_Ticket_Classification.ipynb"

nb = nbf.v4.new_notebook()
nb.metadata = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.13"},
}

cells = [
    nbf.v4.new_markdown_cell(
        """# 🎫 Support Ticket Classification & Prioritization
**Future Interns · Machine Learning Task 2 (2026)**

This notebook implements the complete end-to-end NLP & ML workflow:
1. Dataset Collection & Exploration (`customer_support_tickets.csv`)
2. Data Cleaning (structural missingness audit, duplicate removal, `{product_purchased}` handling)
3. Text Preprocessing with NLTK (lowercasing, regex noise removal, tokenization, stopwords, stemming)
4. Feature Extraction (`TF-IDF` vs `Bag of Words`)
5. Statistical Signal Audit (Chi-square & Cramér's V) + Raw Kaggle Benchmark (4 Scikit-learn models)
6. Operational Semantic Category Classifier (5 business categories, 4 models)
7. Transparent Priority Prediction Engine (`High / Medium / Low` + Critical Escalation + SLA targets)
8. Evaluation: Accuracy, Precision, Recall, F1-score, Confusion Matrices & Class-wise Analysis"""
    ),
    nbf.v4.new_code_cell(
        """import sys, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.nlp_utils import preprocess_with_steps, preprocess_series
from src.priority_engine import predict_priority
from src.semantic_data import build_semantic_corpus

plt.rcParams['figure.facecolor'] = '#FFFFFF'
plt.rcParams['axes.edgecolor'] = '#CBD5E1'
print('Project root:', ROOT)"""
    ),
    nbf.v4.new_markdown_cell("## 1. Dataset Collection & Exploration"),
    nbf.v4.new_code_cell(
        """df_raw = pd.read_csv(ROOT / 'data' / 'customer_support_tickets.csv')
print(f'Shape: {df_raw.shape[0]:,} rows x {df_raw.shape[1]} columns')
print('\\nFull-row duplicates:', df_raw.duplicated().sum())
print('Duplicate (Ticket Subject, Ticket Description) pairs:', df_raw.duplicated(subset=['Ticket Subject', 'Ticket Description']).sum())
print('Rows containing {product_purchased}:', df_raw['Ticket Description'].fillna('').str.contains(r'\\{product_purchased\\}', regex=True).sum())

print('\\nMissing values per column:')
display(df_raw.isnull().sum()[df_raw.isnull().sum() > 0].to_frame('Missing Count'))
df_raw[['Ticket ID', 'Product Purchased', 'Ticket Subject', 'Ticket Type', 'Ticket Priority', 'Ticket Status', 'Ticket Channel']].head(5)"""
    ),
    nbf.v4.new_markdown_cell(
        """### Key Finding: Structural Missingness by `Ticket Status`
Missing values are **not random corruption** — they follow the ticket lifecycle!"""
    ),
    nbf.v4.new_code_cell(
        """miss_cols = ['First Response Time', 'Time to Resolution', 'Resolution', 'Customer Satisfaction Rating']
display(df_raw.groupby('Ticket Status')[miss_cols].apply(lambda g: g.isnull().sum()))"""
    ),
    nbf.v4.new_markdown_cell("## 2 & 3. Data Cleaning & NLTK Text Preprocessing"),
    nbf.v4.new_code_cell(
        """df_clean = pd.read_csv(ROOT / 'data' / 'cleaned_tickets.csv')
print(f'Cleaned rows after removing text-pair duplicates: {len(df_clean):,}')

# Show step-by-step preprocessing on one sample ticket
sample_text = df_clean.loc[0, 'Ticket Description']
sample_prod = df_clean.loc[0, 'Product Purchased']
steps = preprocess_with_steps(sample_text, product_name=sample_prod)
for k in ['raw', 'cleaned_no_punct', 'tokens_no_stopwords', 'stemmed_tokens']:
    print(f'\\n[{k.upper()}]:\\n', steps[k])"""
    ),
    nbf.v4.new_markdown_cell(
        """## 4 & 5. Raw Kaggle Signal Audit & Benchmark (Honest Evaluation)
Before trusting any model accuracy on the Kaggle CSV, we test statistical independence between features and target labels using **Chi-square & Cramér's V**."""
    ),
    nbf.v4.new_code_cell(
        """with open(ROOT / 'models' / 'raw_benchmark_metrics.json', 'r', encoding='utf-8') as f:
    raw_metrics = json.load(f)

sig_df = pd.DataFrame(raw_metrics['dataset_audit']['signal_tests']).T
print('Chi-Square Independence Tests (p > 0.05 = No statistically significant relationship):')
display(sig_df)

rt = raw_metrics['raw_ticket_type_tfidf']
print(f'\\nRaw Kaggle Ticket Type (5-class, TF-IDF) | Majority Baseline: {rt["majority_baseline"]*100:.2f}%')
display(pd.DataFrame({
    m: {k: v for k, v in d.items() if k in ('accuracy', 'precision_weighted', 'recall_weighted', 'f1_weighted')}
    for m, d in rt['models'].items()
}).T)"""
    ),
    nbf.v4.new_markdown_cell(
        """## 6. Operational Semantic Category Classifier (5 Business Categories)
Because the raw Kaggle synthetic labels have zero correlation with ticket text ($p = 0.98$), we evaluate a clean, domain-aligned 300-ticket operational support corpus using **TF-IDF vs Bag of Words** across 4 Scikit-learn models on unseen Stratified splits."""
    ),
    nbf.v4.new_code_cell(
        """with open(ROOT / 'models' / 'semantic_metrics.json', 'r', encoding='utf-8') as f:
    sem_metrics = json.load(f)

st_suite = sem_metrics['tfidf_benchmark']
sb_suite = sem_metrics['bow_benchmark']
comp_rows = []
for m in st_suite['models']:
    comp_rows.append({
        'Model': m,
        'TF-IDF Test Acc': round(st_suite['models'][m]['accuracy'] * 100, 1),
        'TF-IDF Test F1': round(st_suite['models'][m]['f1_weighted'] * 100, 1),
        'TF-IDF 5-Fold CV F1': round(st_suite['models'][m]['cv_f1_mean'] * 100, 1),
        'BoW 5-Fold CV F1': round(sb_suite['models'][m]['cv_f1_mean'] * 100, 1),
    })
print('Best Semantic Model:', st_suite['best_model'])
display(pd.DataFrame(comp_rows))"""
    ),
    nbf.v4.new_markdown_cell("## 7. Bonus: Confusion Matrix & Class-wise Performance Analysis"),
    nbf.v4.new_code_cell(
        """best_name = st_suite['best_model']
best_data = st_suite['models'][best_name]
classes = st_suite['classes']

fig, ax = plt.subplots(figsize=(6.8, 4.8))
sns.heatmap(
    np.array(best_data['confusion_matrix']),
    annot=True, fmt='d', cmap='Blues', cbar=False,
    xticklabels=[c.replace(' & ', ' &\\n') for c in classes],
    yticklabels=[c.replace(' & ', ' &\\n') for c in classes],
    ax=ax
)
ax.set_xlabel('Predicted Category')
ax.set_ylabel('Actual Category')
ax.set_title(f'Confusion Matrix — {best_name} (Unseen Holdout Set)')
plt.xticks(rotation=20, ha='right')
plt.tight_layout()
plt.show()

print('\\nClass-wise Performance Report:')
display(pd.DataFrame(best_data['class_metrics']))"""
    ),
    nbf.v4.new_markdown_cell("## 8. Hybrid Priority Prediction & Sample End-to-End Triage"),
    nbf.v4.new_code_cell(
        """import joblib
model = joblib.load(ROOT / 'models' / 'semantic_category_model.joblib')

sample_tickets = [
    ('I was double charged on my card today and still missing my refund! Urgent please help.', 'Chat'),
    ('Production outage! The web console returns 500 Internal Server Error for all users.', 'Phone'),
    ('Someone changed my email and locked me out of my account. Unrecognized login!', 'Email'),
    ('Please turn off auto-renewal and cancel my monthly subscription.', 'Email'),
    ('No rush — just checking if the Nest Thermostat works with dual-zone heating?', 'Social media'),
]

rows = []
for txt, ch in sample_tickets:
    proc = preprocess_series([txt])[0]
    cat = model.predict([proc])[0]
    conf = float(np.max(model.predict_proba([proc])[0])) * 100
    prio = predict_priority(txt, category=cat, channel=ch)
    rows.append({
        'Ticket': txt[:72] + ('...' if len(txt) > 72 else ''),
        'Category': cat,
        'Conf (%)': round(conf, 1),
        'Priority': prio.priority + (' (CRITICAL)' if prio.is_critical else ''),
        'Score': prio.score,
        'SLA': prio.sla_first_response,
        'Routing Team': prio.routing_team,
    })

display(pd.DataFrame(rows))"""
    ),
    nbf.v4.new_markdown_cell(
        """## 9. How This Improves Support Operations
- **Instant Routing:** Automatically routes tickets to Billing, Technical Engineering, Security, Retention, or Customer Success.
- **SLA Protection:** Urgent security/outage/billing triggers escalate to `< 30 mins` or `< 1 hr` response queues.
- **Auditability:** Every priority score explains the exact keywords & risk factors that triggered it.
- **Interactive Dashboard:** Launch with `streamlit run app.py` for Live Classification, Batch CSV Triage, Support Analytics, and ROI estimation."""
    ),
]

nb.cells = cells
with open(NB_PATH, "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print(f"Wrote notebook: {NB_PATH} ({len(cells)} cells)")
