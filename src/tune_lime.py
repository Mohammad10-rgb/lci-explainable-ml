"""LIME configuration study (kernel width, sampling around instance, perturbation scale). Selected on 40 TRAIN rows only."""
import itertools, json, warnings, numpy as np, pandas as pd, joblib
from .explain import *
warnings.filterwarnings("ignore")
model = joblib.load(A / "model.joblib"); pre = joblib.load(A / "preprocessor.joblib"); Xtr = joblib.load(A / "X_train_processed.joblib"); shap_exp = joblib.load(A / "shap_explainer.joblib")
rows = Xtr.sample(40, random_state=7); res = []
grid = [(kw, False, 1.0) for kw in [None, 2.0, 1.0]] + [(kw, True, sf) for kw in [None, 2.0, 1.0] for sf in [1.0, 0.5, 0.25, 0.1]]
for kw, around, sf in grid:
    cfg = dict(kernel_width=kw, sample_around_instance=around, scale_factor=sf); le = make_lime(Xtr, pre, cfg=cfg); f, g, a = [], [], []
    for i in range(len(rows)):
        r = explain(rows.iloc[[i]], model, None, shap_exp, lime_obj=le, num_samples=LIME_SAMPLES); f.append(r["lime"]["fidelity"]); g.append(r["lime"]["abs_gap"]); a.append(r["agree"]["top3_agreement"])
    res.append(dict(**cfg, mean_fidelity=np.mean(f), median_fidelity=np.median(f), mean_gap=np.mean(g), mean_top3_agree=np.mean(a))); print(res[-1], flush=True)
df = pd.DataFrame(res).sort_values("mean_fidelity", ascending=False); df.to_csv(ROOT / "experiments" / "lime_config_study.csv", index=False)
b = df.iloc[0]; cfg = dict(kernel_width=None if pd.isna(b.kernel_width) else float(b.kernel_width), sample_around_instance=bool(b.sample_around_instance), scale_factor=float(b.scale_factor))
json.dump(cfg, open(A / "lime_config.json", "w")); print("SELECTED", cfg)
