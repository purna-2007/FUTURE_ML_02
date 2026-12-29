# 🎫 SupportLens AI — Support Ticket Classification & Prioritization

**Future Interns · Machine Learning Task 2 (2026)**

An end-to-end NLP & Machine Learning decision-support system that reads raw customer support tickets, automatically classifies them into actionable business categories, predicts **High / Medium / Low** priority levels with auditable SLA rules, and presents insights in a modern **Streamlit** web dashboard and **Jupyter Notebook**.

---

## 🎯 Problem Statement & Business Impact

Support teams receive hundreds to thousands of tickets daily across email, chat, phone, and social media. Manual triage causes:
- Misrouted tickets bouncing between departments
- Urgent billing failures, security lockouts, and outages delayed behind general questions
- Support agents spending time *sorting* instead of *solving*

**SupportLens AI** automates triage so teams respond **faster**, protect **SLAs**, reduce **backlog**, and improve **CSAT**.

---

## ✨ Key Features (Pin-to-Pin Task 2 Coverage)

| Step | Requirement | What's Built |
|---|---|---|
| **1. Data Exploration** | Load CSV, inspect columns, missing values, duplicates | Audited `customer_support_tickets.csv` (8,469 rows × 17 cols); uncovered **structural missingness** tied to `Ticket Status`! |
| **2. Data Cleaning** | Handle missing values, remove duplicates, clean text | Removed 144 duplicate `(Subject, Description)` pairs; replaced `{product_purchased}` placeholder present in 100% of rows. |
| **3. NLP Preprocessing** | Lowercasing, stopwords, punctuation, NLTK tokenization | Full pipeline preserving negation cues (`not`, `no`, `never`) + Porter stemming + interactive step visualizer. |
| **4. Feature Extraction** | TF-IDF numerical features | Compared **`TfidfVectorizer` (unigrams + bigrams)** vs **`CountVectorizer` (Bag of Words)**. |
| **5. Category Classification** | Train Scikit-learn classifiers | Benchmarked **Logistic Regression**, **Linear SVM**, **Multinomial Naive Bayes**, and **Random Forest**. |
| **6. Priority Prediction** | High / Medium / Low priority | Transparent **Hybrid Priority Engine** (0–100 score + Critical Escalation + SLA targets + Routing Team + exact trigger breakdown). |
| **7. Model Evaluation** | Accuracy, Precision, Recall, F1-score | Full holdout & Stratified CV evaluation for **both** Operational Semantic Classifier and Honest Raw Kaggle Benchmark. |
| **8. Optional Bonus** | Confusion Matrix & Class-wise Analysis | Interactive heatmaps, per-class Precision/Recall/F1 tables, top TF-IDF terms, Batch CSV Triage, and Support ROI Estimator. |
| **9. Final Deliverable** | Complete system + docs + GitHub-ready repo | Interactive Streamlit dashboard (`app.py`), executed Jupyter Notebook (`notebooks/Support_Ticket_Classification.ipynb`), modular `src/` package, and business guide. |

---

## 🔍 Crucial Data Science Finding (Honest Signal Audit)

On the uploaded Kaggle dataset (`suraj520/customer-support-ticket-dataset`, 8,469 tickets), **Chi-square & Cramér's V independence tests** reveal that the raw synthetic labels were generated independently of the ticket text:

- `Ticket Subject` vs `Ticket Type`: **χ² = 39.57, p = 0.9807, Cramér's V = 0.034**
- `Ticket Subject` vs `Ticket Priority`: **χ² = 40.86, p = 0.6480, Cramér's V = 0.040**
- `Ticket Type` vs `Ticket Priority`: **χ² = 10.63, p = 0.5613, Cramér's V = 0.021**
- **TF-IDF + Logistic Regression** on raw `Ticket Type` ≈ **20% accuracy** (random chance across 5 classes).

Instead of hiding this or fabricating fake metrics, this project cleanly provides **both**:
1. **Model Suite A — Raw Kaggle Benchmark**: 100% honest evaluation on the original Kaggle labels alongside majority-class baselines.
2. **Model Suite B — Operational Semantic Classifier**: Trained on a clean, diverse, domain-aligned 300-ticket support corpus (5 categories × 60 realistic tickets) paired with an auditable **Hybrid Priority Engine** so live demos, batch CSV triage, and business workflows behave accurately.

---

## ⚖️ How Priority Is Decided (`High / Medium / Low`)

Every ticket receives an auditable **0–100 Urgency Score**:

- **Base Category Risk:** Account & Access (`+24`), Technical Issue (`+22`), Billing & Refunds (`+20`), Cancellation & Subscription (`+16`), Product & Delivery Inquiry (`+8`)
- **Weighted Trigger Signals:**
  - Security / Data loss / Fraud: `+38`
  - Critical outage / Crash / Blocker: `+32`
  - Explicit urgency (`urgent`, `asap`, `immediately`): `+30`
  - Double charge / Payment failure: `+28`
  - Account lockout / 2FA failure: `+26`
  - Repeat contact / Unresolved escalation: `+22`
  - Functional defect / Error: `+16`
  - General inquiry / No rush phrasing: `-10` to `-12`
- **Channel & Emphasis:** Phone (`+6`), Social media (`+5`), Chat (`+4`), multiple exclamation marks (`+6`)

| Tier | Score Range | First Response SLA | Resolution SLA | Action |
|---|---|---|---|---|
| **Critical Escalation** | `75–100` | `< 30 mins` | `< 4 hours` | Page on-call lead immediately |
| **High** | `50–74` | `< 1 hour` | `< 8 hours` | Priority on-call queue |
| **Medium** | `26–49` | `< 4 hours` | `< 24 hours` | Standard specialist shift SLA |
| **Low** | `0–25` | `< 24 hours` | `< 72 hours` | Standard backlog / Help Center |

---

## 🗂️ Project Structure

```text
support-ticket-classifier/
├── data/
│   ├── customer_support_tickets.csv          # Original uploaded Kaggle dataset
│   └── cleaned_tickets.csv                   # Deduplicated, NLTK-cleaned & priority-scored data
├── models/
│   ├── semantic_category_model.joblib        # Saved production TF-IDF + classifier pipeline
│   ├── raw_type_model.joblib                 # Saved raw Kaggle benchmark pipeline
│   ├── semantic_metrics.json                 # Holdout, CV, confusion matrices & top terms
│   └── raw_benchmark_metrics.json            # Raw dataset audit, Chi-square & benchmark metrics
├── notebooks/
│   └── Support_Ticket_Classification.ipynb   # Step-by-step Jupyter Notebook (Steps 1–8)
├── src/
│   ├── nlp_utils.py                          # NLTK cleaning, tokenization, stopwords, stemming
│   ├── priority_engine.py                    # Transparent High/Medium/Low Priority & SLA engine
│   ├── semantic_data.py                      # Diverse 300-ticket operational support corpus
│   └── train_pipeline.py                     # End-to-end training & evaluation script
├── .streamlit/config.toml                    # Light SaaS dashboard theme
├── app.py                                    # Interactive multi-page Streamlit web app
└── requirements.txt
```

---

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download NLTK data (one-time)
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('stopwords')"

# 3. Train models & generate cleaned dataset + metrics
python src/train_pipeline.py

# 4. Launch the interactive Streamlit web dashboard
streamlit run app.py
```

---

## 🛠️ Tech Stack

`Python 3.11+` · `NLTK` · `Scikit-learn` · `Pandas` · `NumPy` · `SciPy` · `Matplotlib` · `Seaborn` · `Streamlit` · `Jupyter Notebook`
