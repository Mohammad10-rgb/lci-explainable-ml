# 🧭 Explainable Non-Compliance Risk Predictor (LIME + SHAP + Streamlit)

Machine Learning – Project 2: *Building and Deploying an Explainable ML Application*.

A LightGBM model predicts whether a firm is **non-compliant (1)** or **compliant (0)** in a labour inspection, using firm profile + annual-account data
(26,614 firms, 28 input features). The Streamlit app returns the prediction **and** explains it with **SHAP** and **LIME**, on the *same* output scale (log-odds), with fidelity / reconstruction diagnostics and an agreement score between the two methods.

| | |
|---|---|
| **Live app** | `<PASTE STREAMLIT URL>` |
| **Repository** | `<PASTE GITHUB URL>` |
| **Dataset** | `LCI_DATASET.csv` (26,831 × 565, Norwegian firm accounts + inspection outcome; target `NonCompliance`) |

## Results at a glance (held-out test set, n = 5,323)
| Model | CV ROC-AUC (5-fold, train) | Test ROC-AUC | Test PR-AUC |
|---|---|---|---|
| Logistic regression (interpretable baseline) | 0.621 | 0.635 | 0.832 |
| Random Forest | 0.662 | 0.658 | 0.845 |
| XGBoost | 0.669 | 0.661 | 0.849 |
| **LightGBM (deployed)** | **0.670** | **0.661** (95% CI 0.643–0.677) | 0.846 |

Explanation quality on 30 random test firms (50 in `experiments/explanation_evaluation_50.csv`): see `experiments/explanation_summary_30.csv` and the report.

## Repository layout
```
app.py                       Streamlit app (inference only – loads artifacts, never trains)
src/common.py                feature lists, stateless cleaning, fitted Preprocessor (train-only fit)
src/train.py                 CV + Optuna tuning, final fit, held-out test evaluation, artifact export
src/explain.py               SHAP + LIME on the same log-odds output; agreement metrics; artifact builder
src/tune_lime.py             LIME configuration study (selected on TRAIN rows only)
src/evaluate_explanations.py 30/50-observation evaluation, representative cases, 5-seed stability, global SHAP
src/eda.py                   EDA figures and summary numbers
artifacts/                   model.joblib, preprocessor.joblib, shap_explainer.joblib, lime_explainer.joblib (+config), metadata.json …
experiments/                 hyper-parameter trials (CSV + Optuna SQLite), model comparison, explanation results, seeds, LIME study
reports/figures/             figures used in the report
data/                        lci_model_data.csv (28 features + target), test_set_raw.csv, sample_firms.csv  (raw CSV not committed)
requirements.txt             pinned dependencies (Python 3.12)
```

## Run the app locally
```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
The saved artifacts are in `artifacts/`, so no training happens at request time.

## Reproduce everything from scratch
```bash
# 1. put LCI_DATASET.csv into data/
python -m src.eda
python -m src.train tune LogisticRegression 0
python -m src.train tune LightGBM 25
python -m src.train tune XGBoost 25
python -m src.train tune RandomForest 12     # resumable; re-run if it stops early
python -m src.train final                    # fits final models, evaluates on test, writes artifacts/ and experiments/
python -m src.explain                        # builds SHAP + LIME artifacts   (run python -m src.tune_lime first to pick the LIME config)
python -m src.evaluate_explanations          # Section 3: 30/50-obs evaluation, cases, seed stability, figures
```
All random seeds are fixed (`SEED = 42`).

## Deploy on Streamlit Community Cloud (free)
1. Push this folder to a **public** GitHub repo (`git init && git add . && git commit -m "init" && git branch -M main && git remote add origin <url> && git push -u origin main`).
2. Go to <https://share.streamlit.io> → **Create app** → pick the repo, branch `main`, main file `app.py` → **Advanced settings → Python 3.12** → **Deploy**.
3. Paste the resulting URL at the top of this README.

## Method notes (what makes the explanations comparable)
* **Same model, same output.** Both explainers explain the raw LightGBM score (**log-odds**); probability = sigmoid(score).
* **1-to-1 feature mapping.** Preprocessing is median imputation + ordinal encoding, so each of the 28 model inputs is exactly one input field of the app.
* **SHAP** – `TreeExplainer` (exact). Baseline = `expected_value`; reconstruction = baseline + Σφ; error is ≈1e-15.
* **LIME** – `LimeTabularExplainer(mode="regression")` on the log-odds, 5,000 samples, fitted on all 28 features, fixed seed. Fidelity = LIME's weighted R². Local prediction = surrogate output at the instance.
  LIME's *local contribution* = weight × standardised feature value (the additive analogue of φ); top-3 ranking, directions and agreement use this. Agreement computed on raw LIME weights is also saved.
* **Agreement** – top-3 overlap / 3; directional agreement = share of shared top-3 features with equal sign.
* **No leakage** – imputer and encoder are fitted on the training split only; tuning uses 5-fold CV inside the training split; the test split is used once; the decision threshold is chosen from out-of-fold training predictions.

## Limitations
Modest predictive power (ROC-AUC ≈ 0.66) – use as a prioritisation aid, not a verdict. Explanations are associative, not causal. The unit of `Business_Age` is assumed to be months.
