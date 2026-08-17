# Credit Card Fraud Detection: Imbalanced Classification & Anomaly Detection

Real transaction fraud analysis at 0.17% positive-class rate — the point of this project isn't "a model that detects fraud," it's demonstrating what actually matters at extreme imbalance: which metric to trust, whether unsupervised anomaly detection can substitute for labels, and what threshold maximizes real financial outcome instead of a textbook score.

## Problem

At 0.17% fraud, a model that never predicts fraud is 99.83% accurate and useless. A bank needs to know: which classifier actually separates fraud from noise, whether unsupervised anomaly detection is a viable option when labels are scarce, and where to set the alert threshold given that a missed fraud and a false alarm have very different costs.

## Dataset

The real [ULB Credit Card Fraud Detection dataset](https://www.openml.org/search?type=data&status=active&id=1597) — 284,807 European cardholder transactions over 48 hours in September 2013, 492 confirmed frauds. See [`data/README.md`](data/README.md).

## Questions answered

1. How severe is the imbalance, and what does it do to `Amount` and time-of-day patterns?
2. Which evaluation metric can be trusted — does ROC-AUC mislead the way it's reputed to under imbalance?
3. Can unsupervised anomaly detection compete with supervised classification when both are evaluated fairly?
4. What threshold actually maximizes financial outcome, not F1?

## Technologies

Python · pandas · scikit-learn (Logistic Regression, Random Forest, Isolation Forest) · XGBoost · Streamlit + Plotly (dashboard) · Matplotlib/Seaborn

## Data cleaning

Dropped 1,081 exact-duplicate rows — a real, documented quirk of this dataset, including 19 duplicate fraud records that would otherwise let the same fraud case leak across train/test and inflate apparent performance. Derived `hour_of_day` from the raw `Time` field (seconds elapsed, wrapped at 24h).

## Methodology

1. **EDA** — class imbalance severity, `Amount` distribution split by class (median vs. mean tell different stories), hourly fraud-rate pattern
2. **Supervised classification** — Logistic Regression, Random Forest, XGBoost, all class-weighted for imbalance, evaluated on **PR-AUC** (not just ROC-AUC, which is shown to be misleading here)
3. **Unsupervised anomaly detection** — Isolation Forest, trained with no fraud labels at all, to quantify what's lost without labeled data
4. **Cost-based threshold optimization** — sweeps the classification threshold, valuing true positives at the fraud's own dollar amount and false positives at a flat $5 review cost, to find the profit-maximizing cutoff instead of defaulting to 0.5
5. **Interactive monitoring dashboard** — Streamlit + Plotly, threshold slider with live cost trade-off

## Visualizations

7 charts in [`reports/figures/`](reports/figures/): class imbalance, amount distributions, hourly pattern, ROC+PR comparison, threshold economics, confusion matrix, feature importance. Full narrative: [`notebooks/fraud_analysis.ipynb`](notebooks/fraud_analysis.ipynb).

## Key findings

| Question | Finding |
|---|---|
| Amount patterns | Median fraud amount ($9.82) is *lower* than legitimate ($22.00) — consistent with "card testing" — but mean fraud ($123.87) is *higher* than legitimate ($88.41), pulled up by a smaller number of large fraudulent charges |
| Time pattern | Fraud rate peaks at 2am (1.45%) — **8.7x** the overall rate (0.17%) — exactly when transaction volume is lowest |
| ROC-AUC vs. PR-AUC | Every model clears 0.94 ROC-AUC, *including unsupervised Isolation Forest* — but PR-AUC ranges from 0.12 (Isolation Forest) to 0.81 (Random Forest), the metric that actually reflects real-world usability |
| Supervised vs. unsupervised | Random Forest (PR-AUC 0.809) vastly outperforms label-free Isolation Forest (PR-AUC 0.117) — quantifies exactly what labeled data is worth here |
| Threshold economics | Optimal threshold is **0.08**, not 0.5 — raises net value from ~$6,900 to **~$12,000** on the test set, because a missed fraud costs far more than a false-alarm review |
| Feature importance | Top predictors are almost entirely anonymized PCA components, not `Amount`/`hour_of_day` — strong predictive power, weak explainability, an honest limitation of anonymized data |

## Business recommendations

1. **Report PR-AUC as the headline metric for any rare-event classifier** — ROC-AUC alone would make the unusable unsupervised detector look production-ready.
2. **Deploy at threshold ≈0.08** — the profit-maximizing cutoff nearly doubles net value versus the naive 0.5 default.
3. **Add step-up authentication or tighter review for 1am-5am transactions** — an 8-9x fraud-rate spike is strong and consistent enough to act on operationally, independent of any model.
4. **Treat unsupervised anomaly detection as a fallback for unlabeled scenarios, not a primary strategy** — its 0.12 PR-AUC quantifies the real cost of not having labels.
5. **Pair the model with a rules engine on raw (non-anonymized) internal features** where available, since PCA-anonymized data trades away exactly the explainability a fraud analyst needs to act on a specific alert.

## Repository structure

```
fraud-detection-analysis/
├── data/
│   ├── raw/            # gitignored — regenerate with src/fetch_data.py
│   ├── processed/       # gitignored — regenerate with src/clean_data.py
│   └── README.md
├── notebooks/
│   └── fraud_analysis.ipynb
├── src/
│   ├── fetch_data.py
│   ├── clean_data.py
│   └── analysis.py
├── dashboard/
│   └── app.py            # Streamlit fraud monitoring dashboard
├── reports/
│   ├── figures/            # 7 PNG charts
│   ├── metrics.json         # generated
│   ├── threshold_economics.csv
│   └── test_predictions.csv  # committed — powers the dashboard without a full retrain
├── requirements.txt
├── .gitignore
└── README.md
```

## How to run

```bash
pip install -r requirements.txt
python src/fetch_data.py     # downloads + converts the raw ARFF (~150 MB)
python src/clean_data.py     # -> data/processed/creditcard_clean.csv
python src/analysis.py       # trains all models, saves figures/metrics/predictions
streamlit run dashboard/app.py   # interactive monitoring dashboard (uses committed predictions)
# or open notebooks/fraud_analysis.ipynb for the full narrative
```

## Resume bullets

- Analyzed 284,807 real credit card transactions (0.17% fraud rate) and demonstrated that ROC-AUC misleads under extreme class imbalance — every model scored above 0.94 ROC-AUC while PR-AUC correctly separated a usable classifier (0.81) from an unusable one (0.12)
- Compared supervised classification (Random Forest, XGBoost, Logistic Regression) against unsupervised anomaly detection (Isolation Forest), quantifying the real value of labeled data for this problem
- Built a cost-based threshold optimizer that raised projected net fraud-prevention value by ~74% over the naive 0.5 cutoff, and shipped it as an interactive Streamlit monitoring dashboard

## Potential interview questions this project prepares you for

- "Why might ROC-AUC be a bad choice for an imbalanced problem?" → the Isolation Forest 0.94 ROC-AUC / 0.12 PR-AUC contrast, directly
- "When would you use unsupervised anomaly detection over supervised classification?" → only when labels aren't available, and even then with realistic expectations
- "How do you pick a classification threshold in practice?" → cost-based sweep, not a default
- "What do you do when your best features are uninterpretable?" → the PCA/explainability trade-off discussion

## Difficulty level

Advanced — genuinely extreme class imbalance (0.17%), a fair supervised-vs-unsupervised comparison (not a strawman), cost-based decision optimization, and a deployed interactive dashboard on top of the analysis.

## Portfolio value

Most public treatments of this exact dataset stop at "here's a confusion matrix and 99.9% accuracy" — a well-known trap under this imbalance. This project's value is the metric discipline (PR-AUC over ROC-AUC), the honest supervised-vs-unsupervised comparison, and turning probabilities into an actual threshold decision with a dollar-denominated justification.

## Skills this project proves

Imbalanced classification (class weighting, PR-AUC evaluation) · unsupervised anomaly detection (Isolation Forest) · cost-based decision optimization · exploratory data analysis with real financial-transaction data · dashboard development (Streamlit + Plotly) · translating model output into an operational, dollar-justified decision
