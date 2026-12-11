"""Section 3: evaluate LIME/SHAP on random held-out test observations + seed-stability check.  python -m src.evaluate_explanations"""
import json, warnings, numpy as np, pandas as pd, joblib
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from .explain import *
warnings.filterwarnings("ignore")
FIG = ROOT / "reports" / "figures"; OUT = ROOT / "experiments"
pre, model = joblib.load(A / "preprocessor.joblib"), joblib.load(A / "model.joblib")
lime_exp, shap_exp = load_lime(), joblib.load(A / "shap_explainer.joblib")
Xte, yte = joblib.load(A / "X_test_processed.joblib"), joblib.load(A / "y_test.joblib"); Xtr = joblib.load(A / "X_train_processed.joblib")

rng = np.random.default_rng(SEED); idx = rng.choice(len(Xte), 50, replace=False)       # first 30 = required sample, all 50 = extended
rows, store = [], {}
for k, i in enumerate(idx):
    r = explain(Xte.iloc[[i]], model, lime_exp, shap_exp, seed=SEED); store[k] = r
    rows.append(dict(k=k, test_row=int(i), actual=int(yte.iloc[i]), prob=r["prob"], margin=r["margin"], lime_fidelity_R2=r["lime"]["fidelity"], lime_local_pred=r["lime"]["local_pred"],
                     lime_gap=r["lime"]["abs_gap"], shap_base=r["shap"]["base"], shap_recon=r["shap"]["recon"], shap_abs_err=r["shap"]["abs_err"], top3_agreement=r["agree"]["top3_agreement"],
                     directional=r["agree"]["directional"], top3_agreement_rawLIMEweights=r["agree"]["top3_agreement_rawweights"], spearman_all=r["agree"]["spearman_all"],
                     top3_shap=", ".join(r["agree"]["top3_shap"]), top3_lime=", ".join(r["agree"]["top3_lime"]), shared=", ".join(r["agree"]["shared"])))
df = pd.DataFrame(rows); df.to_csv(OUT / "explanation_evaluation_50.csv", index=False)
cols = ["lime_fidelity_R2", "lime_gap", "shap_abs_err", "top3_agreement", "directional", "top3_agreement_rawLIMEweights", "spearman_all"]
def summ(d): return d[cols].agg(["mean", "median", "std", "min", "max", "count"]).T
s30, s50 = summ(df.iloc[:30]), summ(df); s30.to_csv(OUT / "explanation_summary_30.csv"); s50.to_csv(OUT / "explanation_summary_50.csv")
print("== 30 obs ==\n", s30.round(4)); print("== 50 obs ==\n", s50.round(4))
d30 = df.iloc[:30]
print("corr(fidelity, top3_agreement) spearman:", spearmanr(d30.lime_fidelity_R2, d30.top3_agreement)[0], " corr(fidelity, |gap|):", spearmanr(d30.lime_fidelity_R2, d30.lime_gap)[0])
print("agreement distribution:", d30.top3_agreement.round(2).value_counts().sort_index().to_dict())

# ---- representative cases (from the 30-observation sample) ----
c1 = d30[(d30.top3_agreement >= 2 / 3)].sort_values("lime_fidelity_R2", ascending=False).iloc[0].k
c2 = d30.sort_values("lime_fidelity_R2").iloc[0].k
c3 = d30.sort_values(["top3_agreement", "spearman_all"]).iloc[0].k
cases = {"Case 1: high fidelity + strong agreement": int(c1), "Case 2: low LIME fidelity": int(c2), "Case 3: substantial disagreement": int(c3)}
corr = Xtr[[c for c in FEATURES if c in FINANCIAL]].corr(method="spearman")
cdet = {}
for name, k in cases.items():
    r = store[k]; phi, c, w = r["shap"]["values"], r["lime"]["contrib"], r["lime"]["weights"]
    fi = np.argsort(-np.abs(phi))[:8][::-1]
    fig, ax = plt.subplots(figsize=(8.5, 4.2)); y = np.arange(len(fi))
    ax.barh(y + .2, phi[fi], .38, label="SHAP (φ)", color="#2b6cb0"); ax.barh(y - .2, c[fi], .38, label="LIME (local contribution)", color="#dd6b20")
    ax.set_yticks(y); ax.set_yticklabels([NICE[FEATURES[i]] for i in fi]); ax.axvline(0, color="k", lw=.6); ax.legend(fontsize=8)
    ax.set_title(f"{name}\n(test obs #{k}: fidelity R²={r['lime']['fidelity']:.2f}, top-3 agreement={r['agree']['top3_agreement']:.2f})", fontsize=10); ax.set_xlabel("contribution to log-odds of non-compliance")
    plt.tight_layout(); fn = f"case_{name.split(':')[0].replace(' ', '').lower()}.png"; plt.savefig(FIG / fn, dpi=150); plt.close()
    top_s = [FEATURES[i] for i in np.argsort(-np.abs(phi))[:3]]; top_l = [FEATURES[i] for i in np.argsort(-np.abs(c))[:3]]
    fin_s = [f for f in top_s + top_l if f in FINANCIAL]
    maxcorr = max([abs(corr.loc[a, b]) for a in fin_s for b in fin_s if a != b], default=np.nan)
    cdet[name] = dict(k=k, test_row=int(df.k.eq(k).pipe(lambda m: df[m].test_row.iloc[0])), fidelity=r["lime"]["fidelity"], gap=r["lime"]["abs_gap"], agree=r["agree"]["top3_agreement"], directional=r["agree"]["directional"],
                      prob=r["prob"], actual=int(df[df.k == k].actual.iloc[0]), top3_shap=top_s, top3_lime=top_l, shared=r["agree"]["shared"], n_cat_in_top3=int(sum(f in CAT_FEATURES for f in top_s + top_l)),
                      max_abs_spearman_between_financial_top_features=float(maxcorr), has_fin=int(r["values"][FEATURES.index("Has_financial_statements")]),
                      shap_top=[(FEATURES[i], float(phi[i])) for i in np.argsort(-np.abs(phi))[:5]], lime_top=[(FEATURES[i], float(c[i])) for i in np.argsort(-np.abs(c))[:5]],
                      sum_abs_shap=float(np.abs(phi).sum()), sum_abs_lime=float(np.abs(c).sum()))
json.dump(cdet, open(OUT / "representative_cases.json", "w"), indent=2, default=float); print(json.dumps(cdet, indent=1, default=float))

# ---- distribution figure ----
fig, ax = plt.subplots(1, 4, figsize=(14, 3.3))
for a, (c, t) in zip(ax, [("lime_fidelity_R2", "LIME weighted fidelity R²"), ("shap_abs_err", "SHAP |reconstruction error|"), ("top3_agreement", "Top-3 agreement"), ("directional", "Directional agreement")]):
    a.hist(d30[c].dropna(), bins=10, color="#3182ce", edgecolor="white"); a.set_title(t, fontsize=10); a.axvline(d30[c].mean(), color="r", ls="--", lw=1)
plt.tight_layout(); plt.savefig(FIG / "explanation_eval_hist.png", dpi=150); plt.close()

# ---- seed stability: ONE observation (the Case-1/representative one), LIME with 5 seeds; SHAP is deterministic ----
k0 = int(c1); i0 = idx[k0]; x0 = Xte.iloc[[i0]]; seeds = [1, 7, 42, 123, 2024]; S = []
for sd in seeds:
    le = load_lime(seed=sd); r = explain(x0, model, lime_exp, shap_exp, seed=sd, lime_obj=le); S.append(r)
Cm = np.array([r["lime"]["contrib"] for r in S]); Wm = np.array([r["lime"]["weights"] for r in S]); phi0 = S[0]["shap"]["values"]
tops = [[FEATURES[i] for i in np.argsort(-np.abs(c))[:5]] for c in Cm]
top3s = [set(t[:3]) for t in tops]; from itertools import combinations
jac3 = np.mean([len(a & b) / len(a | b) for a, b in combinations(top3s, 2)]); jac5 = np.mean([len(set(a) & set(b)) / len(set(a) | set(b)) for a, b in combinations(tops, 2)])
rk = np.mean([spearmanr(np.abs(Cm[a]), np.abs(Cm[b]))[0] for a, b in combinations(range(5), 2)])
sg = np.mean([np.mean(np.sign(Cm[:, j]) == np.sign(Cm[0, j])) for j in range(len(FEATURES))])
from collections import Counter
freq3 = Counter(f for t in top3s for f in t)
stab = dict(observation_test_row=int(i0), seeds=seeds, fidelity_by_seed=[r["lime"]["fidelity"] for r in S], top5_by_seed=tops, mean_pairwise_jaccard_top3=float(jac3), mean_pairwise_jaccard_top5=float(jac5),
            mean_pairwise_spearman_abs_contrib=float(rk), mean_sign_consistency_all_features=float(sg), top3_frequency=dict(freq3), shap_top3=[FEATURES[i] for i in np.argsort(-np.abs(phi0))[:3]],
            agreement_with_shap_top3_by_seed=[r["agree"]["top3_agreement"] for r in S])
json.dump(stab, open(OUT / "seed_stability.json", "w"), indent=2, default=float); print(json.dumps(stab, indent=1, default=float))
top_feats = [f for f, _ in Counter(f for t in tops for f in t).most_common(8)]
fig, ax = plt.subplots(figsize=(8, 4)); xx = np.arange(len(top_feats))
for j, sd in enumerate(seeds): ax.bar(xx + (j - 2) * .15, [Cm[j, FEATURES.index(f)] for f in top_feats], .15, label=f"seed {sd}")
ax.plot(xx, [phi0[FEATURES.index(f)] for f in top_feats], "k*", ms=9, label="SHAP (deterministic)")
ax.set_xticks(xx); ax.set_xticklabels([NICE[f] for f in top_feats], rotation=30, ha="right", fontsize=8); ax.axhline(0, color="k", lw=.5); ax.legend(fontsize=7); ax.set_ylabel("contribution (log-odds)")
ax.set_title("LIME seed stability (5 seeds) – one test observation"); plt.tight_layout(); plt.savefig(FIG / "seed_stability.png", dpi=150); plt.close()

# ---- global SHAP + importance figs ----
import shap
g = joblib.load(A / "shap_global_sample.joblib"); X = g["X"].copy(); X.columns = [NICE[c] for c in X.columns]
plt.figure(); shap.summary_plot(g["shap"], X, show=False, max_display=15); plt.tight_layout(); plt.savefig(FIG / "shap_beeswarm.png", dpi=150, bbox_inches="tight"); plt.close()
plt.figure(); shap.summary_plot(g["shap"], X, plot_type="bar", show=False, max_display=15); plt.tight_layout(); plt.savefig(FIG / "shap_bar.png", dpi=150, bbox_inches="tight"); plt.close()
imp = pd.Series(np.abs(g["shap"]).mean(0), index=FEATURES).sort_values(ascending=False); imp.to_csv(OUT / "global_shap_importance.csv"); print(imp.head(10).round(4))
