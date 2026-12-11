"""Explainable ML app: labour-inspection non-compliance risk, with SHAP + LIME.
INFERENCE ONLY: loads saved artifacts from ./artifacts, never trains."""
import json, warnings
from pathlib import Path
import joblib, numpy as np, pandas as pd, plotly.graph_objects as go, streamlit as st
from src.common import FEATURES, CAT_FEATURES, NUM_FEATURES, FINANCIAL, NICE
from src.explain import explain, load_lime, sigmoid

warnings.filterwarnings("ignore")
ROOT = Path(__file__).parent; A = ROOT / "artifacts"
st.set_page_config(page_title="Non-Compliance Risk Explainer", page_icon="🧭", layout="wide")

# ------------------------------------------------------------------ styling
st.markdown("""
<style>
.block-container{padding-top:1.2rem;max-width:1250px}
.hero{background:linear-gradient(120deg,#0f766e 0%,#1d4ed8 55%,#6d28d9 100%);padding:26px 30px;border-radius:18px;margin-bottom:14px;box-shadow:0 8px 30px rgba(0,0,0,.35)}
.hero h1{margin:0;font-size:2rem;color:#fff}.hero p{margin:6px 0 0;color:#dbeafe;font-size:1.0rem}
.card{background:#111a2e;border:1px solid #1f2b47;border-radius:14px;padding:16px 18px;margin-bottom:10px}
.kpi{background:#111a2e;border:1px solid #1f2b47;border-radius:14px;padding:14px 16px;text-align:center}
.kpi .v{font-size:1.65rem;font-weight:700;color:#2dd4bf}.kpi .l{font-size:.78rem;color:#94a3b8;text-transform:uppercase;letter-spacing:.05em}
.pill{display:inline-block;padding:3px 11px;border-radius:99px;font-size:.8rem;font-weight:600;margin-right:6px}
.good{background:#064e3b;color:#6ee7b7}.warn{background:#78350f;color:#fcd34d}.bad{background:#7f1d1d;color:#fca5a5}
.small{color:#94a3b8;font-size:.85rem}
</style>""", unsafe_allow_html=True)

# ------------------------------------------------------------------ cached artifact loading (no training!)
@st.cache_resource(show_spinner="Loading saved model & explainers…")
def load_all():
    return dict(pre=joblib.load(A / "preprocessor.joblib"), model=joblib.load(A / "model.joblib"), shap=joblib.load(A / "shap_explainer.joblib"),
                lime=load_lime(), meta=json.load(open(A / "metadata.json")), glob=joblib.load(A / "shap_global_sample.joblib"),
                examples=pd.read_csv(ROOT / "data" / "sample_firms.csv"))
S = load_all(); META = S["meta"]; CATS = META["categories"]; RNG = META["feature_ranges"]; MED = META["medians"]; THR_TUNED = META["threshold"]

def fmt(f, v):
    if f in CAT_FEATURES: return CATS[f][int(v)]
    return f"{v:,.0f}"

# ------------------------------------------------------------------ sidebar inputs
st.sidebar.markdown("## 🧭 Firm to assess")
ex = S["examples"]
def load_example():
    k = st.session_state["ex_pick"]
    if k == "— enter manually —": return
    r = ex.iloc[int(k.split("#")[1].split()[0])]
    for c in CAT_FEATURES: st.session_state[c] = str(int(float(r[c]))) if c == "Industry_Code" else (r[c] if isinstance(r[c], str) else "Unknown")
    st.session_state["Has_financial_statements"] = bool(r["Has_financial_statements"])
    st.session_state["Business_Age"] = int(r["Business_Age"]) if pd.notna(r["Business_Age"]) else int(MED["Business_Age"])
    st.session_state["Number_of_Employees"] = int(r["Number_of_Employees"])
    for c in FINANCIAL: st.session_state[c] = float(r[c]) if pd.notna(r[c]) else float(MED[c])
    st.session_state["true_label"] = int(r["NonCompliance"])
options = ["— enter manually —"] + [f"Example #{i} (real held-out firm)" for i in range(len(ex))]
st.sidebar.selectbox("Quick-start with a real test-set firm", options, key="ex_pick", on_change=load_example)

with st.sidebar.expander("🏢 Firm profile", expanded=True):
    ind = st.selectbox("Industry code (NACE division)", CATS["Industry_Code"][:-1], key="Industry_Code", index=CATS["Industry_Code"].index("47") if "47" in CATS["Industry_Code"] else 0)
    cty = st.selectbox("County", CATS["County"][:-1], key="County")
    vat = st.selectbox("Registered in VAT register?", [c for c in CATS["IsRegisteredVATregister"] if c != "Unknown"], key="IsRegisteredVATregister")
    emp_reg = st.selectbox("Registered in employment register?", [c for c in CATS["IsRegisteredEmploymentregister"] if c != "Unknown"], key="IsRegisteredEmploymentregister")
    age = st.number_input("Business age (months)", min_value=-1000, max_value=5000, value=int(MED["Business_Age"]), step=1, key="Business_Age", help="Time since registration (unit assumed to be months, as in the source data).")
    emp = st.number_input("Number of employees", min_value=-10, max_value=1_000_000, value=int(MED["Number_of_Employees"]), step=1, key="Number_of_Employees")
has_fin = st.sidebar.toggle("📑 Annual accounts available", value=True, key="Has_financial_statements", help="Switch off if the firm has no filed accounts; financial fields are then imputed with training medians.")
fin_vals = {}
if has_fin:
    with st.sidebar.expander("💰 Financial statements (currency units, mostly NOK)", expanded=False):
        for c in FINANCIAL:
            fin_vals[c] = st.number_input(NICE[c], value=float(MED[c]), step=1000.0, format="%.0f", key=c)
st.sidebar.markdown("---")
thr = st.sidebar.slider("Decision threshold for 'Non-compliant'", 0.30, 0.95, float(round(THR_TUNED, 2)), 0.01, help=f"Default {THR_TUNED:.2f} = threshold that maximised balanced accuracy on out-of-fold training predictions.")
lime_seed = st.sidebar.number_input("LIME random seed", 0, 10_000, 42, 1, help="LIME is stochastic; change the seed to see how stable the explanation is.")

# ------------------------------------------------------------------ validation
errors, warns = [], []
if age < 0: errors.append("Business age cannot be negative.")
if emp < 1: errors.append("Number of employees must be at least 1.")
if not (age != age or emp != emp):
    if age > RNG["Business_Age"][1]: warns.append(f"Business age is above the range seen in training (≤ {RNG['Business_Age'][1]:,.0f}); predictions are extrapolations.")
    if emp > RNG["Number_of_Employees"][1]: warns.append(f"Employee count is above the typical training range (≤ {RNG['Number_of_Employees'][1]:,.0f}).")
    if 0 < emp < 6: warns.append("The training data only contains firms with ≥ 6 employees (labour-inspection scope).")
for c, v in fin_vals.items():
    if not np.isfinite(v): errors.append(f"{NICE[c]} must be a finite number.")
    elif v < RNG[c][0] or v > RNG[c][1]: warns.append(f"{NICE[c]} = {v:,.0f} is outside the 0.1–99.9 percentile of training data.")

# ------------------------------------------------------------------ hero
st.markdown("""<div class="hero"><h1>🧭 Non-Compliance Risk Explainer</h1>
<p>A LightGBM model estimates the probability that a firm is non-compliant in a labour inspection, and explains <b>why</b> using SHAP and LIME side-by-side.</p></div>""", unsafe_allow_html=True)
if errors:
    for e in errors: st.error(e)
    st.stop()

# ------------------------------------------------------------------ build observation & explain (cached by inputs+seed)
raw = {"Industry_Code": ind, "County": cty, "IsRegisteredVATregister": vat, "IsRegisteredEmploymentregister": emp_reg, "Business_Age": float(age),
       "Number_of_Employees": float(emp), "Has_financial_statements": int(has_fin)}
for c in FINANCIAL: raw[c] = fin_vals.get(c, np.nan)
obs = pd.DataFrame([raw])[FEATURES]
@st.cache_data(show_spinner="Computing SHAP and LIME explanations…")
def run(obs_json, seed):
    x = S["pre"].transform(pd.DataFrame([json.loads(obs_json)]).reindex(columns=FEATURES))
    return explain(x, S["model"], S["lime"], S["shap"], seed=int(seed)), x
R, X1 = run(json.dumps({k: (None if (isinstance(v, float) and v != v) else v) for k, v in raw.items()}), lime_seed)
p1 = R["prob"]; pred = int(p1 >= thr); shp, lim, agr = R["shap"], R["lime"], R["agree"]
vals = X1.iloc[0].values
for w in warns: st.warning(w)

tabs = st.tabs(["🎯 Prediction", "🧩 SHAP", "🍋 LIME", "🤝 Agreement", "💬 Plain language", "📊 Model & global view"])

def contrib_chart(v, title, color_pos="#f97316", color_neg="#38bdf8", top=10):
    order = np.argsort(-np.abs(v))[:top][::-1]
    labels = [f"{NICE[FEATURES[i]]} = {fmt(FEATURES[i], vals[i])}" for i in order]
    fig = go.Figure(go.Bar(x=v[order], y=labels, orientation="h", marker_color=[color_pos if v[i] > 0 else color_neg for i in order],
                           text=[f"{v[i]:+.3f}" for i in order], textposition="outside", cliponaxis=False))
    fig.update_layout(title=title, height=440, margin=dict(l=10, r=30, t=50, b=30), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", xaxis_title="contribution to log-odds of NON-compliance", font=dict(size=12))
    fig.add_vline(x=0, line_color="#64748b"); return fig

# ---------------------------------------------------------------- TAB 1
with tabs[0]:
    c1, c2 = st.columns([1.15, 1])
    with c1:
        g = go.Figure(go.Indicator(mode="gauge+number", value=p1 * 100, number={"suffix": "%", "font": {"size": 46}}, title={"text": "Probability of NON-compliance"},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#f97316" if pred else "#2dd4bf"}, "bgcolor": "#1f2b47",
                   "steps": [{"range": [0, 50], "color": "#0f2a2a"}, {"range": [50, thr * 100], "color": "#2a2a12"}, {"range": [thr * 100, 100], "color": "#3b1414"}],
                   "threshold": {"line": {"color": "white", "width": 3}, "value": thr * 100}}))
        g.update_layout(height=330, margin=dict(l=20, r=20, t=60, b=10), paper_bgcolor="rgba(0,0,0,0)", font={"color": "#e6edf7"}); st.plotly_chart(g, width="stretch")
    with c2:
        label = "NON-COMPLIANT (flag for inspection)" if pred else "COMPLIANT (lower priority)"
        st.markdown(f"<div class='card'><span class='pill {'bad' if pred else 'good'}'>Predicted outcome</span><h3 style='margin:.4rem 0'>{label}</h3>"
                    f"<span class='small'>Rule: flag as non-compliant if P ≥ {thr:.2f}. At the conventional 0.50 cut-off the outcome would be "
                    f"<b>{'non-compliant' if p1 >= .5 else 'compliant'}</b>.</span></div>", unsafe_allow_html=True)
        pr = pd.DataFrame({"Class": ["Compliant (0)", "Non-compliant (1)"], "Predicted probability": [f"{1 - p1:.1%}", f"{p1:.1%}"]})
        st.markdown("**Predicted class probabilities**"); st.dataframe(pr, hide_index=True, width="stretch")
        st.markdown(f"<div class='small'>Base rate in training data: {META['pos_rate']:.1%} non-compliant. Raw model score (log-odds) = <b>{R['margin']:+.3f}</b>.</div>", unsafe_allow_html=True)
        if "true_label" in st.session_state and st.session_state.get("ex_pick", "").startswith("Example"):
            st.info(f"Ground truth for this real test firm: **{'non-compliant' if st.session_state['true_label'] else 'compliant'}**.")
    st.caption("⚠️ The model's discriminative power is modest (test ROC-AUC ≈ 0.66): treat the probability as a prioritisation signal, not a verdict.")

# ---------------------------------------------------------------- TAB 2
with tabs[1]:
    st.subheader("SHAP — exact additive attribution of the model's log-odds")
    a, b, c, d = st.columns(4)
    for col, v, l in [(a, f"{shp['base']:+.4f}", "Baseline E[f(x)] (log-odds)"), (b, f"{shp['recon']:+.4f}", "Reconstructed output (base + Σφ)"), (c, f"{R['margin']:+.4f}", "Model output f(x)"), (d, f"{shp['abs_err']:.2e}", "|Reconstruction error|")]:
        col.markdown(f"<div class='kpi'><div class='v'>{v}</div><div class='l'>{l}</div></div>", unsafe_allow_html=True)
    st.markdown(f"<div class='small'>📐 <b>Scale:</b> log-odds (raw LightGBM score). Baseline ≈ {shp['base_prob']:.1%} probability; final probability = sigmoid(output) = {p1:.1%}. Orange bars push toward <b>non-compliance</b>, blue bars toward compliance.</div>", unsafe_allow_html=True)
    st.plotly_chart(contrib_chart(shp["values"], "Top-10 SHAP values (φ) for this firm", "#f97316", "#38bdf8"), width="stretch")

# ---------------------------------------------------------------- TAB 3
with tabs[2]:
    st.subheader("LIME — local linear surrogate fitted around this firm")
    a, b, c, d = st.columns(4)
    for col, v, l in [(a, f"{lim['fidelity']:.3f}", "Local weighted fidelity R²"), (b, f"{R['margin']:+.4f}", "Black-box output f(x) (log-odds)"), (c, f"{lim['local_pred']:+.4f}", "LIME surrogate output (log-odds)"), (d, f"{lim['abs_gap']:.4f}", "|Black-box − surrogate|")]:
        col.markdown(f"<div class='kpi'><div class='v'>{v}</div><div class='l'>{l}</div></div>", unsafe_allow_html=True)
    quality = "good" if lim["fidelity"] >= .7 else ("warn" if lim["fidelity"] >= .4 else "bad")
    st.markdown(f"<span class='pill {quality}'>{'High' if quality=='good' else 'Moderate' if quality=='warn' else 'Low'} fidelity</span> "
                f"<span class='small'>Same scale as SHAP (log-odds). Surrogate probability = {sigmoid(lim['local_pred']):.1%} vs model {p1:.1%}. "
                f"Bars show LIME's local contribution = weight × standardised feature value (the additive analogue of φ).</span>", unsafe_allow_html=True)
    st.plotly_chart(contrib_chart(lim["contrib"], "Top-10 LIME local contributions for this firm", "#f97316", "#38bdf8"), width="stretch")
    with st.expander("Raw LIME weights (per +1 std of each feature)"):
        st.dataframe(pd.DataFrame({"Feature": [NICE[f] for f in FEATURES], "Value": [fmt(f, v) for f, v in zip(FEATURES, vals)], "LIME weight": lim["weights"], "LIME contribution": lim["contrib"]}).sort_values("LIME contribution", key=abs, ascending=False), hide_index=True, width="stretch")

# ---------------------------------------------------------------- TAB 4
with tabs[3]:
    st.subheader("Do SHAP and LIME tell the same story?")
    a, b, c = st.columns(3)
    da = "n/a (no shared features)" if np.isnan(agr["directional"]) else f"{agr['directional']:.0%}"
    for col, v, l in [(a, f"{agr['top3_agreement']:.2f}  ({round(agr['top3_agreement']*3)}/3)", "Top-3 feature agreement"), (b, da, "Directional agreement (shared features)"), (c, f"{agr['spearman_all']:.2f}", "Rank correlation, all 28 features")]:
        col.markdown(f"<div class='kpi'><div class='v'>{v}</div><div class='l'>{l}</div></div>", unsafe_allow_html=True)
    l, r = st.columns(2)
    l.markdown("**SHAP top-3 (|φ|)**"); l.write(" › ".join(f"`{NICE[f]}`" for f in agr["top3_shap"]))
    r.markdown("**LIME top-3 (|contribution|)**"); r.write(" › ".join(f"`{NICE[f]}`" for f in agr["top3_lime"]))
    st.markdown("Shared: " + (", ".join(f"**{NICE[f]}**" for f in agr["shared"]) if agr["shared"] else "_none_"))
    ts = np.argsort(-np.abs(shp["values"]))[:8]
    fig = go.Figure([go.Bar(name="SHAP φ", x=[NICE[FEATURES[i]] for i in ts], y=shp["values"][ts], marker_color="#38bdf8"), go.Bar(name="LIME contribution", x=[NICE[FEATURES[i]] for i in ts], y=lim["contrib"][ts], marker_color="#f97316")])
    fig.update_layout(barmode="group", height=380, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(t=30, b=10), yaxis_title="log-odds contribution"); st.plotly_chart(fig, width="stretch")
    st.caption("Both methods explain the **same output** (log-odds) of the **same model**, and every bar maps to one user-entered input field. Agreement = |top-3 ∩ top-3| / 3. Directional agreement = share of the shared features whose signs match.")

# ---------------------------------------------------------------- TAB 5
with tabs[4]:
    st.subheader("In plain language")
    def phr(i, v): 
        f = FEATURES[i]; up = v > 0
        return f"**{NICE[f].lower()}** ({fmt(f, vals[i])}) — {'raises' if up else 'lowers'} the estimated risk"
    top = np.argsort(-np.abs(shp["values"]))[:3]; vs = "higher" if p1 > META["pos_rate"] else "lower"
    st.markdown(f"""<div class='card'>
Our model estimates a **{p1:.0%} chance** that this firm would be found non-compliant in an inspection — {vs} than the overall average of {META['pos_rate']:.0%}. {'On our decision rule this firm would be flagged for closer attention.' if pred else 'On our decision rule this firm would not be flagged as a priority.'}<br><br>
The three things that mattered most for <i>this</i> firm were:<br>
1. {phr(top[0], shp['values'][top[0]])}<br>2. {phr(top[1], shp['values'][top[1]])}<br>3. {phr(top[2], shp['values'][top[2]])}<br><br>
Two independent explanation methods (SHAP and LIME) {'largely agree' if agr['top3_agreement'] >= 2/3 else 'only partly agree' if agr['top3_agreement'] > 0 else 'do not agree'} on the top drivers ({round(agr['top3_agreement']*3)} of 3 shared).
{'Because they agree, the highlighted factors are fairly reliable for this case.' if agr['top3_agreement'] >= 2/3 else 'Because they differ, treat the individual factors with extra caution.'}</div>""", unsafe_allow_html=True)
    st.markdown("#### What these explanations can and cannot tell you")
    st.markdown(f"""- **Association, not causation.** A factor that pushes the risk up is *correlated* with non-compliance in past data; changing it would not necessarily change the outcome.
- **Modest accuracy.** The model ranks non-compliant firms above compliant ones only about two times in three (ROC-AUC ≈ {META['test_at_0_5']['roc_auc']:.2f}); many firms get similar scores.
- **LIME is an approximation.** It fits a straight line around this firm (fidelity R² = {lim['fidelity']:.2f}; 1.0 would be perfect). The model is far from linear, so LIME's numbers are rougher than SHAP's and can change slightly with the random seed.
- **SHAP is exact for the model, but shares credit.** When inputs are correlated (e.g. revenue, costs and payroll move together), credit is split among them in somewhat arbitrary ways.
- **Data limits.** Missing accounts are filled with typical values; firms very different from the training data (very large or very new) are predicted less reliably.
- **Use for prioritisation, with human judgement** — never as the sole basis for a decision about a firm.""")

# ---------------------------------------------------------------- TAB 6
with tabs[5]:
    st.subheader("Model card & global behaviour")
    t = META["test_at_0_5"]; tt = META["test_at_tuned"]
    cols = st.columns(5)
    for col, v, l in [(cols[0], "LightGBM", "Deployed model"), (cols[1], f"{t['roc_auc']:.3f}", "Test ROC-AUC"), (cols[2], f"{t['pr_auc']:.3f}", "Test PR-AUC"), (cols[3], f"{tt['balanced_acc']:.3f}", f"Balanced acc. @ {THR_TUNED:.2f}"), (cols[4], f"{META['n_train']:,}/{META['n_test']:,}", "Train / test rows")]:
        col.markdown(f"<div class='kpi'><div class='v'>{v}</div><div class='l'>{l}</div></div>", unsafe_allow_html=True)
    st.caption(f"95% bootstrap CI for test ROC-AUC: {META['auc_ci95'][0]:.3f}–{META['auc_ci95'][1]:.3f}.")
    cmp_ = pd.read_csv(ROOT / "experiments" / "model_comparison.csv").drop(columns=["best_params"])
    st.dataframe(cmp_.round(4), hide_index=True, width="stretch")
    g = S["glob"]; imp = pd.Series(np.abs(g["shap"]).mean(0), index=[NICE[f] for f in FEATURES]).sort_values()[-15:]
    fig = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color="#2dd4bf")); fig.update_layout(title="Global importance: mean |SHAP| (1,500 test firms)", height=470, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10, t=50)); st.plotly_chart(fig, width="stretch")
    c1, c2 = st.columns(2)
    for col, fn, cap in [(c1, "roc_pr_curves.png", "ROC / PR curves (held-out test)"), (c2, "shap_beeswarm.png", "SHAP beeswarm")]:
        p = ROOT / "reports" / "figures" / fn
        if p.exists(): col.image(str(p), caption=cap)
st.markdown("<div class='small' style='text-align:center;margin-top:18px'>Inference only — the app loads saved artifacts (model, preprocessor, SHAP & LIME explainers) and never retrains.</div>", unsafe_allow_html=True)
