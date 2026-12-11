import json, pandas as pd, numpy as np
from pathlib import Path
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
R = Path(__file__).resolve().parents[1]; F = R / "reports" / "figures"; X = R / "experiments"
rep = json.load(open(X / "final_test_report.json")); ex = json.load(open(X / "report_extras.json")); eda = json.load(open(X / "eda_summary.json"))
cases = json.load(open(X / "representative_cases.json")); stab = json.load(open(X / "seed_stability.json"))
mc = pd.read_csv(X / "model_comparison.csv"); s30 = pd.read_csv(X / "explanation_summary_30.csv", index_col=0); s50 = pd.read_csv(X / "explanation_summary_50.csv", index_col=0)
lcs = pd.read_csv(X / "lime_config_study.csv"); glob = pd.read_csv(X / "global_shap_importance.csv", index_col=0).iloc[:, 0]
d = Document(); sec = d.sections[0]; sec.page_width, sec.page_height = Cm(21), Cm(29.7)
for m in ("left_margin", "right_margin"): setattr(sec, m, Cm(2.2))
sec.top_margin = sec.bottom_margin = Cm(2.2)
st = d.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(11); st.paragraph_format.space_after = Pt(6); st.paragraph_format.line_spacing = 1.12
for n, sz, col in [("Heading 1", 17, "1F3A5F"), ("Heading 2", 13.5, "1F3A5F"), ("Heading 3", 11.5, "2B6CB0")]:
    h = d.styles[n]; h.font.name = "Calibri"; h.font.size = Pt(sz); h.font.bold = True; h.font.color.rgb = RGBColor.from_string(col)
    h.element.rPr.rFonts.set(qn("w:asciiTheme"), "minorHAnsi") if False else None
    h.paragraph_format.space_before = Pt(14 if n == "Heading 1" else 10); h.paragraph_format.space_after = Pt(4); h.paragraph_format.keep_with_next = True
def P(t="", bold=False, italic=False, align=None, size=None, after=None):
    p = d.add_paragraph(); parts = t.split("**")
    for i, s in enumerate(parts):
        r = p.add_run(s); r.bold = bold or (i % 2 == 1); r.italic = italic
        if size: r.font.size = Pt(size)
    if align: p.alignment = align
    if after is not None: p.paragraph_format.space_after = Pt(after)
    return p
def B(t):
    p = d.add_paragraph(style="List Bullet"); parts = t.split("**")
    for i, s in enumerate(parts): r = p.add_run(s); r.bold = i % 2 == 1
    p.paragraph_format.space_after = Pt(2); return p
def shade(c, hexcol):
    tcPr = c._tc.get_or_add_tcPr(); sh = OxmlElement("w:shd"); sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), hexcol); tcPr.append(sh)
def T(rows, header=True, widths=None, size=9.5, caption=None):
    t = d.add_table(rows=len(rows), cols=len(rows[0])); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            c = t.cell(i, j); c.text = ""; p = c.paragraphs[0]; r = p.add_run(str(v)); r.font.size = Pt(size); p.paragraph_format.space_after = Pt(1)
            if header and i == 0: r.bold = True; r.font.color.rgb = RGBColor(255, 255, 255); shade(c, "1F3A5F")
            elif i % 2 == 0: shade(c, "EEF3FA")
            if widths: c.width = Cm(widths[j])
    if caption: P(caption, italic=True, size=9, after=8)
    else: d.add_paragraph().paragraph_format.space_after = Pt(2)
def FIG(fn, w=15.5, cap=None):
    d.add_picture(str(F / fn), width=Cm(w)); d.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    if cap: P(cap, italic=True, size=9, align=WD_ALIGN_PARAGRAPH.CENTER)
f3 = lambda v: f"{v:.3f}"
# ============================== TITLE
for _ in range(3): d.add_paragraph()
P("Machine Learning – Project 2", size=13, align=WD_ALIGN_PARAGRAPH.CENTER, after=2)
P("Building and Deploying an Explainable ML Application", bold=True, size=24, align=WD_ALIGN_PARAGRAPH.CENTER, after=4)
P("Predicting labour-inspection non-compliance with LightGBM, explained by SHAP and LIME", italic=True, size=13, align=WD_ALIGN_PARAGRAPH.CENTER, after=24)
T([["Course", "Machine Learning – IBA Karachi (MS Data Science)"], ["Due date", "11 December 2026, 11:55 PM"], ["Group members", "<Name 1> (ERP …), <Name 2> (ERP …), <Name 3> (ERP …)"],
   ["Deployed app", "<PASTE STREAMLIT URL>"], ["GitHub repository", "<PASTE GITHUB URL>"]], header=False, widths=[4, 12])
d.add_page_break()
# ============================== 0. SUMMARY
d.add_heading("Executive summary", 1)
P(f"We built, evaluated, explained and deployed a classifier that estimates whether a firm will be found **non-compliant** in a labour inspection. The data contain {rep['n_rows']:,} firms (after removing exact duplicates) with 28 usable input features; {rep['pos_rate']:.1%} of firms are non-compliant. "
  f"An interpretable logistic regression and three black-box models (Random Forest, XGBoost, LightGBM) were tuned with 5-fold cross-validation on the training split only. **LightGBM** had the best cross-validated ROC-AUC (0.670) and was deployed; on the untouched test set it achieves ROC-AUC {rep['test_at_0_5']['roc_auc']:.3f} (95% bootstrap CI {rep['auc_ci95'][0]:.3f}–{rep['auc_ci95'][1]:.3f}) versus {rep['lr_test']['roc_auc']:.3f} for logistic regression. The signal in these data is genuinely weak, and we report this openly.")
P(f"The Streamlit application accepts one firm, validates the input, and shows the predicted probability together with **SHAP** and **LIME** explanations on the *same* log-odds scale, LIME fidelity (R²), SHAP reconstruction error, top-3 and directional agreement, and a plain-language explanation with limitations. "
  f"On 30 random held-out firms, SHAP reconstructs the model output to machine precision (mean |error| = {ex['shap_err_mean30']:.1e}), LIME's weighted fidelity averages {s30.loc['lime_fidelity_R2','mean']:.2f}, and top-3 agreement between the two methods averages {s30.loc['top3_agreement','mean']:.2f}. "
  "LIME is stable across random seeds for a well-behaved observation but less so for low-fidelity ones.")
# ============================== 1. MODELLING
d.add_heading("1. Modelling workflow", 1)
d.add_heading("1.1 Problem description", 2)
P("Labour inspectorates cannot visit every firm. The task is a **binary classification**: given a firm’s profile (industry, county, registrations, age, size) and its annual accounts, predict `NonCompliance` (1 = non-compliant, 0 = compliant) so that inspections can be prioritised. "
  "Explanations matter here because an inspector must be able to see *why* a firm was ranked high, and because the factors driving a ranking should be sanity-checked by domain experts before the model is trusted.")
d.add_heading("1.2 Dataset characteristics", 2)
T([["Property", "Value"], ["Source file", "LCI_DATASET.csv (publicly shared course dataset; Norwegian firms, inspection outcome)"],
   ["Raw size", f"{eda['rows_raw']:,} rows × {eda['cols_raw']} columns ({eda['all_missing_cols']} columns entirely empty; only {eda['cols_gt50pct_nonnull']} columns are >50% populated)"],
   ["Rows after removing exact duplicates", f"{eda['rows']:,} ({eda['dup_removed']} duplicates removed) – meets the ≥ 25,000 requirement"],
   ["Target", f"NonCompliance – {rep['pos_rate']:.1%} positive (imbalanced ≈ 3.2 : 1)"],
   ["Usable input features", "28 (> 15 required): 4 categorical, 23 numeric, 1 availability flag"],
   ["Excluded", "Checklist_ID (identifier), Checklist_Content (free text of the inspection checklist), 100+ empty or near-empty accounting columns, Industry_Main_Area_Code (redundant with Industry_Code), Currency_code and Fiscal_accounting_type (missing for 25% of firms and almost constant)"]],
  widths=[5, 11.5], caption="Table 1. Dataset summary.")
P("**Why those columns?** The checklist columns describe the inspection itself rather than the firm, are identifier-like (1,756 distinct texts) and would not be available for a new firm; keeping them risks leakage and makes the app unusable. "
  "Of the 565 columns, 457 contain any data, but most are sector-specific accounting lines (banks, insurers) that are empty for the vast majority of firms. We kept 21 well-populated, general-purpose financial statement lines plus the profile fields, so that **every model input is a field a user can type into the app**.")
d.add_heading("1.3 Exploratory analysis and preprocessing", 2)
FIG("eda_overview.png", 16.5, "Figure 1. Target balance, missingness of the model inputs, and non-compliance rate across employee-count quintiles.")
B(f"**Non-compliance falls with firm size:** from {list(eda['rate_by_emp_quintile'].values())[0]:.0%} in the smallest quintile (6–9 employees) to {list(eda['rate_by_emp_quintile'].values())[-1]:.0%} in the largest. VAT-registered firms are less often non-compliant ({eda['rate_by_vat']['Ja']:.0%} vs {eda['rate_by_vat']['Nei']:.0%}).")
B("**Financial fields are missing together** (~25% of firms have no filed accounts) – missingness is therefore a firm-level event, which we encode as the flag `Has_financial_statements`. Tax_payable (45%) and Deferred_tax (64%) are additionally missing for many firms that do file accounts.")
B("**Heavy tails and sign anomalies:** financial amounts span ten orders of magnitude and include negative payroll or cost values (credit entries). Tree ensembles are invariant to monotone scaling, so we kept raw values rather than clipping.")
B(f"**Cleaning:** {eda['neg_age']:,} impossible negative `Business_Age` values set to missing; county names with broken UTF-8 repaired; the single ‘Not specified’ registration value treated as missing; 217 exact duplicate rows removed (they could otherwise appear in both train and test).")
P("**Leakage-safe preprocessing.** Only *stateless, row-wise* cleaning is applied before splitting. Everything that learns from data (median imputation, category-to-integer encoding) lives in a `Preprocessor` object that is **fitted on the training split only** and then applied to the test split and to app inputs. "
  "Ordinal encoding was chosen for the tree models so that each model input corresponds to exactly one app field – this is what allows SHAP and LIME to be mapped back to original features without aggregating dummy columns. "
  "No oversampling (SMOTE) was used: probability outputs should stay calibrated to the real 76/24 prior, and resampling inside cross-validation is a well-known source of optimistic CV scores.")
d.add_heading("1.4 Model experiments and hyper-parameter selection", 2)
P(f"The data were split once, stratified 80/20 (seed 42): {rep['n_train']:,} training and {rep['n_test']:,} test rows. All selection used **5-fold stratified cross-validation inside the training split**; the test split was evaluated once at the end.")
T([["Model", "Search", "Trials", "Best CV ROC-AUC (± sd)"],
   ["Logistic regression (baseline)", "Grid over C ∈ {0.001,…,10}; one-hot + standardise + median impute in a pipeline", "5", f"{mc.cv_auc[0]:.4f} ± {mc.cv_std[0]:.4f}"],
   ["Random Forest", "Optuna TPE: trees, depth, min leaf, max features", "12", f"{mc.cv_auc[1]:.4f} ± {mc.cv_std[1]:.4f}"],
   ["XGBoost", "Optuna TPE: trees, depth, learning rate, subsample, colsample, min child weight, L2", "25", f"{mc.cv_auc[2]:.4f} ± {mc.cv_std[2]:.4f}"],
   ["LightGBM", "Optuna TPE: trees, leaves, learning rate, subsample, colsample, min child samples, L2", "25", f"{mc.cv_auc[3]:.4f} ± {mc.cv_std[3]:.4f}"]], widths=[4, 8, 1.5, 3], caption="Table 2. Hyper-parameter experiments (all trials are logged in experiments/hyperparameter_trials.csv and the Optuna SQLite file).")
bp = rep["best_params"]
P(f"**Final choice.** LightGBM and XGBoost are statistically indistinguishable on CV (0.6696 vs 0.6692, fold sd ≈ 0.01); we selected LightGBM because it had the highest CV score, which is the pre-declared rule, and because it is fast and has native SHAP support. Final parameters: {bp['n_estimators']} trees, {bp['num_leaves']} leaves, learning rate {bp['learning_rate']:.4f}, subsample {bp['subsample']:.2f}, colsample {bp['colsample_bytree']:.2f}, min child samples {bp['min_child_samples']}, L2 = {bp['reg_lambda']:.2f}. "
  "A low learning rate with many shallow-ish trees and heavy column subsampling is what the search preferred – consistent with a noisy, weak-signal problem where strong regularisation helps.")
d.add_heading("1.5 Final predictive performance (held-out test set)", 2)
rows = [["Model", "CV AUC", "Test ROC-AUC", "Test PR-AUC", "Brier", "Log-loss"]]
for _, r in mc.iterrows(): rows.append([r.model, f3(r.cv_auc), f3(r.test_roc_auc), f3(r.test_pr_auc), f3(r.test_brier), f3(r.test_log_loss)])
T(rows, widths=[4.5, 2.2, 2.8, 2.6, 2, 2.4], caption="Table 3. Model comparison. CV and test AUCs agree closely (no leakage-driven gap).")
FIG("roc_pr_curves.png", 15.5, "Figure 2. ROC and precision–recall curves on the held-out test set. The dashed line in the PR panel is the 76% base rate.")
t5, tt = rep["test_at_0_5"], rep["test_at_tuned"]; cm = rep["confusion_tuned"]
P(f"**Operating point.** At the default 0.5 threshold the model flags almost every firm as non-compliant (accuracy {t5['accuracy']:.3f} ≈ the 76.3% majority-class rate; balanced accuracy only {t5['balanced_acc']:.3f}), so accuracy is a misleading metric here. We therefore chose a threshold from **out-of-fold training predictions** by maximising balanced accuracy: **{rep['threshold']:.2f}**. "
  f"On the test set this gives balanced accuracy {tt['balanced_acc']:.3f}, F1 {tt['f1']:.3f}, with confusion matrix [[TN={cm[0][0]}, FP={cm[0][1]}], [FN={cm[1][0]}, TP={cm[1][1]}]] – i.e. {cm[1][1]/(cm[1][0]+cm[1][1]):.0%} of non-compliant and {cm[0][0]/(cm[0][0]+cm[0][1]):.0%} of compliant firms are identified correctly. ROC-AUC and PR-AUC do not depend on the threshold. "
  "The honest summary is that the model is a **useful but modest ranking tool** (ROC-AUC ≈ 0.66), not an accurate classifier.")
d.add_heading("1.6 Accuracy versus interpretability", 2)
P(f"Logistic regression is interpretable by construction (one coefficient per feature or category) but reaches test ROC-AUC {rep['lr_test']['roc_auc']:.3f}; LightGBM reaches {t5['roc_auc']:.3f}. A paired bootstrap of the test set gives an AUC gain of **+{ex['auc_diff'][0]:.3f} (95% CI {ex['auc_diff'][1]:.3f} to {ex['auc_diff'][2]:.3f})**, so the improvement is statistically real (the interval excludes zero) but small in practical terms; PR-AUC improves by 0.015 and the Brier score by 0.004.")
P("**Our judgement:** the gain justifies the black box only conditionally. For a ranking used to prioritise *inspections* – where a few extra percentage points of AUC translate into better use of scarce inspector time at essentially zero marginal cost – and where post-hoc explanations (SHAP/LIME) can be shown, we consider the trade acceptable. "
  "It would not be acceptable if the model were used for sanctions or if the explanations could not be validated: the logistic regression’s most influential terms are individual industry dummies (e.g. industry 78 and 87 strongly negative), which is just as readable but captures less of the size/finance interactions that the boosted trees exploit. "
  "Because the absolute performance is low for both, a sensible deployment would keep the simple model as a monitoring benchmark.")
# ============================== 2. EXPLAINABILITY
d.add_heading("2. Explainability findings", 1)
d.add_heading("2.1 Implementation of SHAP and LIME on the same output", 2)
B("**Common output scale.** Both methods explain the raw LightGBM score, i.e. the **log-odds** of non-compliance; probability = sigmoid(score). Explaining probabilities with one method and log-odds with the other would make magnitudes incomparable.")
B("**SHAP:** `shap.TreeExplainer` (path-dependent, exact for trees). Baseline = `expected_value`; reconstructed output = baseline + Σφ; absolute error = |reconstructed − model output|.")
B("**LIME:** `LimeTabularExplainer(mode='regression')` run on the log-odds function, 5,000 perturbations, a ridge surrogate on **all 28 features** (no feature pre-selection, so the reported fidelity refers to the surrogate that produces the explanation). Fidelity = LIME’s kernel-weighted R²; ‘local prediction’ = surrogate output at the instance. Categorical features (industry, county, registrations) are handled as categoricals.")
B("**Mapping to original features:** the model’s 28 input columns are exactly the app’s input fields, so no dummy-column aggregation is needed.")
B("**Comparable LIME importance.** LIME reports a weight per +1 standard deviation of a feature, while SHAP reports a contribution at the observed value. We therefore convert LIME to a *local contribution* = weight × standardised feature value, which makes LIME an additive decomposition of the surrogate output just as SHAP decomposes the model output. Top-3 ranking, directions and agreement use these contributions; agreement based on raw LIME weights is saved as well (mean 0.32 vs 0.48 – raw weights agree less because a weight is not an amount of ‘credit’).")
B("**Agreement metrics:** top-3 agreement = |top-3(SHAP) ∩ top-3(LIME)| / 3 using absolute importance; directional agreement = fraction of the shared top-3 features whose signs match (undefined when nothing is shared).")
d.add_heading("2.2 LIME configuration study", 2)
P("LIME’s defaults gave almost identical fidelity (R² ≈ 0.42) for every observation, a symptom of a neighbourhood that is effectively global. We ran a small configuration study (kernel width, sampling around the instance, perturbation scale) on **40 random training rows** – never on test data – and chose the configuration with the highest mean fidelity (default kernel, sampling around the instance, perturbation scale × 0.25).")
rows = [["Kernel width", "Around instance", "Scale", "Mean R²", "Mean |gap| (log-odds)", "Top-3 agreement"]]
for _, r in lcs.iloc[[0, 2, 6, 9, 10, 14]].iterrows(): rows.append(["default" if pd.isna(r.kernel_width) else r.kernel_width, "yes" if r.sample_around_instance else "no", r.scale_factor, f3(r.mean_fidelity), f3(r.mean_gap), f3(r.mean_top3_agree)])
T(rows, widths=[2.4, 2.6, 1.6, 2.2, 3.8, 3], caption="Table 4. Selected rows of the LIME configuration study (training rows). Fidelity barely moves with the configuration; a narrow kernel (1.0) lowers weighted R² but makes the surrogate match the model’s output at the instance 5–6× more closely – a real fidelity/locality trade-off.")
d.add_heading("2.3 Global picture", 2)
FIG("shap_beeswarm.png", 12.5, "Figure 3. Global SHAP summary (1,500 test firms). Colour = feature value, x-axis = effect on log-odds of non-compliance.")
top5 = ", ".join(f"{k.replace('_', ' ')} ({v:.3f})" for k, v in glob.head(5).items())
P(f"Mean |SHAP| ranks: {top5}. Smaller firms (fewer employees) push the prediction toward non-compliance, consistent with the EDA. Industry code, payroll and public fees owed follow. Mean |φ| values are small in absolute terms (≈ 0.1–0.2 log-odds), which is the SHAP-level counterpart of the model’s modest AUC.")
d.add_heading("2.4 Summary over 30 random held-out observations", 2)
P("Section 3 of the brief asks for 30 observations while the report outline mentions 50; we evaluated **50** random test firms (seed 42) and report the **first 30 as the primary result**, with all 50 alongside. All figures in this section use LightGBM’s log-odds output.")
def srow(lbl, k, fmt="{:.3f}"): return [lbl, fmt.format(s30.loc[k, "mean"]), fmt.format(s30.loc[k, "median"]), fmt.format(s30.loc[k, "std"]), fmt.format(s30.loc[k, "min"]), fmt.format(s30.loc[k, "max"]), fmt.format(s50.loc[k, "mean"]), fmt.format(s50.loc[k, "median"])]
T([["Metric", "Mean (30)", "Median (30)", "SD", "Min", "Max", "Mean (50)", "Median (50)"], srow("LIME weighted fidelity R²", "lime_fidelity_R2"), srow("|LIME surrogate − model| (log-odds)", "lime_gap"),
   ["SHAP |reconstruction error|", f"{ex['shap_err_mean30']:.1e}", f"{ex['shap_err_median30']:.1e}", "–", "–", f"{ex['shap_err_max50']:.1e} (max of 50)", f"{s50.loc['shap_abs_err','mean']:.1e}", f"{s50.loc['shap_abs_err','median']:.1e}"],
   srow("Top-3 agreement", "top3_agreement"), srow("Directional agreement (n = 27 / 47 with ≥1 shared)", "directional"), srow("Spearman rank corr., all features", "spearman_all")],
  widths=[4.6, 1.7, 1.8, 1.3, 1.3, 2, 1.7, 1.8], size=8.5, caption="Table 5. Explanation-quality statistics (first 30 of the 50 random test firms, and all 50).")
FIG("explanation_eval_hist.png", 16.5, "Figure 4. Distribution of the four main quantities over the 30 observations (red dashed = mean).")
B("**SHAP is exact:** reconstruction error is ~10⁻¹⁵ (floating-point), confirming baseline + Σφ equals the model’s log-odds output. This is a sanity check of the pipeline, not a finding about the data.")
B(f"**LIME fidelity is moderate (R² ≈ {s30.loc['lime_fidelity_R2','mean']:.2f}, range {s30.loc['lime_fidelity_R2','min']:.2f}–{s30.loc['lime_fidelity_R2','max']:.2f}), and never ‘high’ in the conventional sense (> 0.8).** Roughly 57% of the local variance of the log-odds is *not* captured by a linear surrogate. With a noisy, weak-signal boosted model, local behaviour is dominated by many small step-like tree effects and interactions (industry × county, size × payroll) that a straight line cannot represent. The surrogate’s output at the instance differs from the model’s by {s30.loc['lime_gap','mean']:.2f} log-odds on average (median {s30.loc['lime_gap','median']:.2f}) – comparable to the *entire* spread of predicted log-odds for typical firms.")
B(f"**Agreement is partial:** on average {s30.loc['top3_agreement','mean']*3:.1f} of 3 top features are shared (distribution over 30 firms: 0/3 in 3, 1/3 in 13, 2/3 in 12, 3/3 in 2). When features are shared they usually point the same way (mean directional agreement {s30.loc['directional','mean']:.2f}; median 1.0). Fidelity and agreement are positively related (Spearman ρ ≈ 0.41): the better the surrogate fits, the more it agrees with SHAP.")
d.add_heading("2.5 Representative cases", 2)
c1, c2, c3 = cases.values(); e1, e2, e3 = ex["c1"], ex["c2"], ex["c3"]
d.add_heading("Case 1 – high LIME fidelity with strong agreement (test observation #26)", 3)
P(f"Predicted P(non-compliant) = {c1['prob']:.2f} (actual: compliant). Fidelity R² = {c1['fidelity']:.2f} – the highest of the 30 – and **3/3 top features shared with 100% directional agreement**: industry code {e1['industry']} (specialised construction; SHAP −0.30, LIME −0.24, towards compliance), cost of goods (−0.21 / −0.08) and county {e1['county']} (+0.14 / +0.11). Top-5 LIME features were identical under all five seeds.")
FIG("case_case1.png", 12.5, "Figure 5. SHAP vs LIME contributions, Case 1.")
P("**Why they agree.** The dominant drivers are two *categorical* look-ups (industry, county) whose effect is close to additive and independent of the other inputs, which is exactly the structure a linear surrogate captures and SHAP attributes cleanly. "
  f"**Caveats:** even here the surrogate misses the model output by {c1['gap']:.2f} log-odds, and LIME shrinks the cost-of-goods effect to about 40% of SHAP’s. This firm’s cost-of-goods and payroll values lie in the lowest 0.05% of the training distribution (negative amounts – a data-quality oddity), so part of the ‘strong agreement’ rests on an unusual input; the model itself was unbothered because trees treat all values below the lowest split alike.")
d.add_heading("Case 2 – low LIME fidelity (test observation #12)", 3)
P(f"P = {c2['prob']:.2f} (actual: non-compliant). Fidelity R² = **{c2['fidelity']:.2f}**, the lowest of the 30, and no shared top-3 features. SHAP’s top drivers are public fees owed (−0.27), industry code {e2['industry']} (+0.21) and payroll cost (−0.06); LIME’s are county, business age and employees.")
FIG("case_case2.png", 12.5, "Figure 6. SHAP vs LIME contributions, Case 2.")
P(f"**Possible reasons.** (i) Industry code {e2['industry']} is *rare*: only {e2['industry_train_n']} of {rep['n_train']:,} training firms carry it, so the model’s large category effect (+0.21) is an extreme-value estimate that a surrogate fitted on frequency-sampled categories rarely sees; LIME draws categories from their training frequencies, so almost no perturbed sample matches industry {e2['industry']}. "
  f"(ii) Every financial amount of this firm is in the top 5–10% of the training data (public fees owed at the {e2['pct']['Public_fees_owed']:.0f}th percentile, payroll at the {e2['pct']['Payroll_cost']:.0f}th): the model reacts to thresholds in that sparse tail where LIME’s Gaussian perturbations (scaled by a heavy-tailed standard deviation) cannot place samples. "
  "(iii) Strong interactions (rare industry × large firm) are invisible to a linear surrogate. These explanations are consistent with the data but are hypotheses; we did not run an ablation to prove them.")
d.add_heading("Case 3 – substantial LIME/SHAP disagreement (test observation #5)", 3)
P(f"P = {c3['prob']:.2f} (actual: non-compliant). LIME fidelity is 0.40, and the surrogate matches the model output closely (gap only {c3['gap']:.2f} log-odds), yet **top-3 agreement is 0/3**. SHAP: public fees owed (−0.12), payroll cost (−0.06), industry code {e3['industry']} (+0.05). LIME: number of employees (+0.09), county (+0.04), total current assets (−0.03).")
FIG("case_case3.png", 12.5, "Figure 7. SHAP vs LIME contributions, Case 3.")
P("**Possible reasons.** This is the instructive case: the two methods explain the same output equally well in total, but **distribute it differently**. The firm’s financial block (public fees owed, payroll, cost of goods, current assets) lies at the 90–93rd percentile and these variables are highly collinear (Spearman ρ ≈ 0.89–0.95 with revenue and costs in the training data). "
  "A tree-based SHAP attribution credits the features the trees actually split on; LIME’s ridge regression is free to distribute the same combined effect over any of the correlated columns, and its choice flips with small changes in the sample. "
  "Whenever an additive decomposition is not unique, two valid methods can disagree on *which* feature gets the credit. The agreement metric therefore partly measures collinearity, not just explanation quality – a point we also show to the user in the app’s limitations text. A second contributor is the choice of reference: SHAP measures movement away from the average prediction, whereas LIME’s contributions are measured relative to the neighbourhood mean.")
d.add_heading("2.6 LIME seed-stability experiment", 2)
P(f"For test observation #26 (Case 1, row {stab['observation_test_row']}) we generated LIME explanations with five seeds {stab['seeds']}. SHAP is deterministic and is shown for reference.")
fb = stab["fidelity_by_seed"]
T([["Quantity", "Result"], ["Top-3 features per seed", "Industry code, County, Cost of goods in all 5 runs (mean pairwise Jaccard = 1.00)"], ["Top-5 features per seed", "identical set in all 5 runs (Jaccard = 1.00): + Payroll cost, Number of employees"],
   ["Mean pairwise Spearman of |contribution| (all 28 features)", f"{stab['mean_pairwise_spearman_abs_contrib']:.2f}"], ["Sign consistency across seeds (all 28 features)", f"{stab['mean_sign_consistency_all_features']:.0%}"],
   ["LIME fidelity R² by seed", ", ".join(f"{v:.3f}" for v in fb)], ["Top-3 agreement with SHAP by seed", "1.00 for all five seeds"]], widths=[7, 9.5], caption="Table 6. Seed stability for Case 1.")
FIG("seed_stability.png", 13, "Figure 8. LIME contributions per seed for the most frequent features; black stars = SHAP.")
sp = ex["seed_sup"]
P(f"The important features are **very stable** for this observation, and the ordering of the top five is unchanged; only the small tail of features changes sign. This stability is, however, specific to a well-behaved case. As a supplementary check we repeated the experiment for the other two cases: for the low-fidelity Case 2 the top-3 sets overlap with mean Jaccard {sp['c2']['jaccard3']:.2f} (Number of employees replaces Industry code in one seed), and for the disagreement Case 3 only {sp['c3']['jaccard3']:.2f} (the third feature alternates between payroll cost, the employment-register flag and county). "
  "So **LIME’s seed-stability degrades exactly where its fidelity and agreement with SHAP are weakest**, and the app exposes a seed input so users can see this for themselves.")
# ============================== 3. APPLICATION
d.add_heading("3. Application and deployment", 1)
d.add_heading("3.1 Interface design", 2)
P("The app (Streamlit, dark theme) is organised so that a non-expert can follow the story left-to-right:")
B("**Sidebar – input.** Firm profile (industry, county, registrations, age, employees) and a collapsible ‘financial statements’ panel with 21 numeric fields; a toggle for ‘annual accounts available’ (off → fields are imputed with training medians and the flag is 0); a quick-start selector that loads one of 40 real held-out firms; the decision threshold; and the LIME seed.")
B("**Input validation.** Hard errors (negative age, fewer than 1 employee, non-finite numbers) stop the run; soft warnings flag values outside the 0.1–99.9 percentile range of the training data or employee counts below the 6-employee minimum seen in training.")
B("**Tabs.** (1) Prediction – gauge with the decision threshold, predicted class and **both class probabilities**; (2) SHAP – baseline, reconstructed output, model output, absolute reconstruction error, explicit scale statement (log-odds), top-10 bar chart; (3) LIME – fidelity R², black-box and surrogate outputs and their gap on the same scale, top-10 bar chart, raw weights; (4) Agreement – top-3 lists, overlap score, directional agreement, side-by-side bars; (5) Plain language – a short narrative for non-technical users plus limitations; (6) Model & global view – model card, comparison table, global SHAP.")
P("[Insert 2–3 screenshots of the deployed app here: Prediction tab, SHAP/LIME tabs, Agreement tab.]", italic=True)
d.add_heading("3.2 Deployment architecture", 2)
T([["Layer", "Implementation"], ["Hosting", "Streamlit Community Cloud, deployed from the public GitHub repository (main branch, app.py, Python 3.12)"],
   ["Model artifacts", "artifacts/model.joblib (LightGBM), preprocessor.joblib (imputation + encoding fitted on train only), metadata.json (categories, training ranges, threshold, metrics)"],
   ["Explainer artifacts", "shap_explainer.joblib (TreeExplainer), lime_explainer.joblib (LIME’s fitted training distribution + categorical maps – rebuilt on load, because the LIME object holds a non-picklable closure), lime_config.json, shap_global_sample.joblib"],
   ["Inference path", "input form → validation → one-row DataFrame → Preprocessor.transform → LightGBM raw score → TreeExplainer + LIME (5,000 samples, ≈ 0.15 s) → Plotly charts. Nothing is trained or tuned at request time; results are cached per input and seed."],
   ["Dependencies", "requirements.txt with exact versions (numpy 2.5.4, pandas 3.0.6, scikit-learn 1.9.1, lightgbm 4.7.0, shap 0.54.1, lime 0.2.0.1, streamlit 1.68.0, …)"]], widths=[3.2, 13.3], caption="Table 7. Deployment architecture.")
d.add_heading("3.3 Basic MLOps practices", 2)
B("**Version control and structure:** one GitHub repository with code in `src/`, README with reproduction commands, pinned `requirements.txt` and `.python-version`.")
B("**Experiment tracking:** every hyper-parameter trial (parameters, mean and sd of CV AUC) is stored in `experiments/hyperparameter_trials.csv` and an Optuna SQLite study; final metrics in `final_test_report.json`; LIME configuration study, explanation evaluation, cases and seed stability are stored as CSV/JSON so every number in this report is regenerable.")
B("**Reproducibility:** fixed seeds (42), stage-wise CLI (`python -m src.train tune|final`, `src.explain`, `src.evaluate_explanations`), deterministic train/test split.")
B("**Artifact separation and metadata:** model, preprocessor and explainers are versioned together; `metadata.json` carries the category lists, training ranges used for input validation and the chosen threshold, so the app and training code cannot drift apart.")
B("**Testing:** the app was exercised headlessly (Streamlit AppTest) for the default input, a real example, ‘no accounts’ mode and invalid inputs. SHAP reconstruction and a seed-reproducibility check act as built-in consistency tests.")
d.add_heading("3.4 Deployment challenges and how we resolved them", 2)
T([["Challenge", "Resolution"],
   ["LIME explainer could not be pickled (it stores a local kernel function).", "Persist LIME’s fitted ingredients (training matrix, categorical names) and rebuild the explainer at load time; no retraining involved."],
   ["SHAP (log-odds) and LIME (probability by default) explain different outputs, and LIME’s weights are per standard deviation.", "Run LIME in regression mode on the raw log-odds; compare via LIME local contributions (weight × standardised value); document the scale in the UI."],
   ["Dummy columns would break the mapping from explanations to user inputs.", "Ordinal-encode categoricals so the 28 model columns equal the 28 form fields."],
   ["Missing accounts: the model must accept firms without financial data.", "Median imputation inside the train-fitted Preprocessor plus an explicit availability flag the user can toggle."],
   ["LIME is stochastic, so the same input could give different explanations.", "Seeded LIME (default 42), results cached by (input, seed), seed exposed in the sidebar."],
   ["Library compatibility (NumPy 2 / pandas 3, SHAP vs. LightGBM output shapes, Streamlit deprecations).", "Pinned exact versions; code handles list-vs-array SHAP output; replaced deprecated Streamlit arguments."],
   ["Single-core sandbox/limited time for tuning.", "Resumable, stage-wise Optuna search stored in SQLite."]], widths=[7, 9.5], caption="Table 8. Challenges and resolutions.")
# ============================== 4. LIMITATIONS
d.add_heading("4. Limitations and ethical considerations", 1)
B("**Weak predictive signal.** ROC-AUC ≈ 0.66; the model should prioritise, not decide. Performance on subgroups (small vs large firms, rare industries) was not audited and may be worse.")
B("**Explanations are associative.** SHAP and LIME describe the model, not causal effects on compliance; a firm cannot ‘fix’ its county or industry.")
B("**Explanation quality is moderate.** LIME’s R² ≈ 0.43 and partial agreement with SHAP mean individual feature rankings should be read as indicative; collinear financial variables make attributions non-unique.")
B("**Data quality.** Negative payroll/cost values, missing accounts and the unknown unit of `Business_Age` (assumed months) limit interpretability; categories with few firms (e.g. industry 9, n = 36) give unstable effects.")
B("**Fairness.** County and industry influence predictions; using them to target firms could produce uneven scrutiny of regions or sectors and should be reviewed by domain experts before operational use.")
# ============================== 5. LINKS & TEAM
d.add_heading("5. Links and team notes", 1)
T([["Item", "Link / details"], ["Deployed application", "<PASTE STREAMLIT URL>"], ["GitHub repository", "<PASTE GITHUB URL>"]], widths=[5, 11.5])
d.add_heading("Individual contributions", 3)
T([["Member", "Contribution"], ["<Name 1>", "<e.g. data cleaning, EDA, baseline and tuning experiments>"], ["<Name 2>", "<e.g. SHAP/LIME implementation, evaluation of 30 observations, seed study>"], ["<Name 3>", "<e.g. Streamlit app, deployment, README/MLOps, report>"]], widths=[4, 12.5])
d.add_heading("Declaration of AI tool use", 3)
P("Claude (Anthropic) was used as an AI assistant to help design the pipeline, write and debug the Python code (preprocessing, tuning, SHAP/LIME evaluation, Streamlit app), and draft this report. The team ran the code, inspected the outputs and results, and takes responsibility for understanding and defending the implementation, experimental results and explanations presented here. <Edit this paragraph to reflect your actual use.>")
d.add_heading("Appendix – how to read the figures of merit", 3)
P("ROC-AUC: probability that a random non-compliant firm is ranked above a random compliant one (0.5 = chance). PR-AUC: area under the precision–recall curve (baseline = 0.763 for this prevalence). Brier / log-loss: quality of probabilities. LIME fidelity R²: kernel-weighted R² of the local linear surrogate on the perturbation sample. SHAP reconstruction error: |baseline + Σφ − f(x)|.", size=10)
d.save(R / "reports" / "Project2_Report.docx"); print("saved")
