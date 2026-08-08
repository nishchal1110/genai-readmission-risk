# 🏥 AI-Powered Patient Readmission Risk & Insight Generator

**A GenAI-powered analytics pipeline that predicts 30-day hospital readmission risk and auto-generates plain-language clinical summaries for care teams.**

🔗 **Live Dashboard:** https://genai-readmission-risk-iypvnq5nm3tsdfojgegfxw.streamlit.app/

---

## The Problem

Hospitals lose significant money and patient trust to preventable 30-day readmissions. Predictive models can flag at-risk patients, but a raw probability score doesn't tell a care manager *why* a patient is high-risk or *what to do about it*. This project closes that gap — combining a trained ML model with an LLM that turns model output into actionable, human-readable clinical narratives.

## What This Does

1. **Predicts** 30-day readmission risk for diabetic inpatients using an XGBoost classifier trained on 101,766 real hospital encounters
2. **Explains** each individual prediction using SHAP values — showing exactly which factors drove a specific patient's risk score, not just global feature importance
3. **Generates** a plain-language clinical summary and follow-up recommendation for each high-risk patient using Claude (Anthropic's LLM API), grounded in the real SHAP-driven risk factors
4. **Visualizes** everything in an interactive Streamlit dashboard with filters, risk scores, and AI-generated summaries side by side

## Results

| Metric | Logistic Regression | XGBoost |
|---|---|---|
| ROC-AUC | 0.647 | **0.681** |
| Recall (high-risk class) | 0.54 | **0.59** |
| Precision (high-risk class) | 0.17 | 0.18 |

The model was deliberately tuned to favor **recall over precision** — in a clinical setting, missing a high-risk patient carries a much higher cost than a false alarm. `scale_pos_weight` was used to address the dataset's class imbalance (only ~11% of patients were readmitted within 30 days).

**Top predictors of readmission** (by SHAP/feature importance): number of prior inpatient visits, discharge disposition, diabetes medication status, total prior healthcare visits, and diagnosis category.

## Tech Stack

- **Data & ML:** Python, Pandas, NumPy, Scikit-learn, XGBoost, SHAP
- **GenAI:** Claude API (Anthropic) — `claude-haiku-4-5`
- **Visualization:** Matplotlib, Seaborn, Streamlit
- **Deployment:** Streamlit Community Cloud, GitHub

## How It Works

```
Raw hospital data (101,766 encounters)
        │
        ▼
Data cleaning & feature engineering (107 features)
        │
        ▼
XGBoost classifier → readmission risk score
        │
        ▼
SHAP explainer → top 3 risk factors per patient
        │
        ▼
Claude API → plain-language clinical summary + recommendation
        │
        ▼
Streamlit dashboard (filters, risk scores, AI summaries)
```

## Dataset

[Diabetes 130-US Hospitals for Years 1999-2008](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008) (UCI Machine Learning Repository) — 101,766 anonymized inpatient encounters. No real patient-identifiable data is used; this is a published, de-identified research dataset.

## Running Locally

```bash
git clone https://github.com/nishchal1110/genai-readmission-risk.git
cd genai-readmission-risk
pip install -r requirements.txt

# Add your own Anthropic API key
echo "ANTHROPIC_API_KEY=your_key_here" > .env

streamlit run src/dashboard.py
```

Note: the full notebook (`notebooks/`) contains the complete data cleaning, model training, SHAP analysis, and AI insight generation pipeline. The dashboard reads from pre-generated outputs in `outputs/` for speed.

## Screenshots

*(Add 2-3 screenshots here: the Patient Risk Explorer tab, an AI-generated summary close-up, and the EDA tab)*

## Responsible AI Note

The LLM prompt explicitly instructs the model to avoid making medical diagnoses and to reference only the data-driven risk factors identified by the underlying ML model — the AI's role is to translate model output into plain language, not to introduce independent clinical judgment.

---

Built as a follow-up project to the Tata GenAI Powered Data Analytics job simulation (Forage).
