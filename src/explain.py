"""LIME + SHAP on the SAME model output (log-odds / raw margin of the final LightGBM model).
Both explainers work on the preprocessed matrix whose 28 columns map 1:1 to the user's input fields."""
import json, numpy as np, pandas as pd, joblib, shap
from pathlib import Path
from lime.lime_tabular import LimeTabularExplainer
from sklearn.utils import check_random_state
from .common import *

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "artifacts"
LIME_SAMPLES = 5000
LIME_SEED = 42

def margin(model, X):
    """raw model score (log-odds) -- the one common output scale used by BOTH explainers"""
    X = pd.DataFrame(X, columns=FEATURES) if not isinstance(X, pd.DataFrame) else X
    return model.predict(X, raw_score=True) if hasattr(model, "booster_") else model.predict(X, output_margin=True)

def sigmoid(z): return 1 / (1 + np.exp(-z))

def lime_config():
    p = A / "lime_config.json"
    return json.load(open(p)) if p.exists() else dict(kernel_width=None, sample_around_instance=False, scale_factor=1.0)

def _apply(le, cfg):
    le.scaler.scale_ = le.scaler.scale_ * cfg["scale_factor"] if cfg["sample_around_instance"] else le.scaler.scale_
    for i in le.categorical_features: le.scaler.mean_[i], le.scaler.scale_[i] = 0.0, 1.0
    return le

def make_lime(Xtr, pre, seed=LIME_SEED, cfg=None):
    cfg = cfg or lime_config()
    cat_idx = [FEATURES.index(c) for c in CAT_FEATURES]
    names = {FEATURES.index(c): pre.categories_[c] for c in CAT_FEATURES}
    return _apply(LimeTabularExplainer(Xtr.values.astype(float), feature_names=FEATURES, categorical_features=cat_idx, categorical_names=names,
                                mode="regression", discretize_continuous=False, random_state=seed,
                                sample_around_instance=cfg["sample_around_instance"], kernel_width=cfg["kernel_width"]), cfg)

def load_lime(path=None, seed=LIME_SEED):
    """LimeTabularExplainer holds a local closure (kernel) so it cannot be pickled directly: we persist its
    fitted ingredients (training distribution, categorical maps) and rebuild it instantly on load -- no model retraining."""
    r = joblib.load(path or A / "lime_explainer.joblib")
    cfg = lime_config()
    return _apply(LimeTabularExplainer(r["training_data"], feature_names=r["feature_names"], categorical_features=r["categorical_features"],
                                categorical_names=r["categorical_names"], mode="regression", discretize_continuous=False, random_state=seed,
                                sample_around_instance=cfg["sample_around_instance"], kernel_width=cfg["kernel_width"]), cfg)

def build_artifacts():
    pre, model = joblib.load(A / "preprocessor.joblib"), joblib.load(A / "model.joblib")
    Xtr, Xte = joblib.load(A / "X_train_processed.joblib"), joblib.load(A / "X_test_processed.joblib")
    lime_exp = make_lime(Xtr, pre)
    joblib.dump(dict(training_data=Xtr.values.astype(float), feature_names=FEATURES, categorical_features=[FEATURES.index(c) for c in CAT_FEATURES],
                     categorical_names={FEATURES.index(c): pre.categories_[c] for c in CAT_FEATURES}), A / "lime_explainer.joblib", compress=3)
    shap_exp = shap.TreeExplainer(model); joblib.dump(shap_exp, A / "shap_explainer.joblib", compress=3)
    s = Xte.sample(1500, random_state=SEED); sv = _shap_values(shap_exp, s)
    joblib.dump(dict(X=s, shap=sv, base=_base(shap_exp)), A / "shap_global_sample.joblib", compress=3)
    print("saved explainers; base value (log-odds) =", _base(shap_exp))

def _base(e): return float(np.ravel(e.expected_value)[-1])
def _shap_values(e, X):
    v = e.shap_values(X)
    if isinstance(v, list): v = v[-1]
    v = np.asarray(v); return v[..., -1] if v.ndim == 3 else v

def explain(x_proc: pd.DataFrame, model, lime_exp, shap_exp, seed=LIME_SEED, num_samples=LIME_SAMPLES, lime_obj=None):
    """x_proc: 1-row preprocessed DataFrame. Returns every quantity the app/report needs."""
    x = x_proc[FEATURES].astype(float); row = x.values[0]
    f_x = float(margin(model, x)[0])
    # ---------------- SHAP ----------------
    phi = _shap_values(shap_exp, x)[0]; base = _base(shap_exp); recon = base + phi.sum()
    # ---------------- LIME (regression mode on the log-odds) ----------------
    le = lime_obj or lime_exp
    le.random_state = check_random_state(seed)                       # reproducible for a given seed
    exp = le.explain_instance(row, lambda Z: margin(model, Z), num_features=len(FEATURES), num_samples=num_samples)
    w = np.zeros(len(FEATURES))
    for i, wi in exp.local_exp[1] if 1 in exp.local_exp else list(exp.local_exp.values())[0]: w[i] = wi
    mu, sd = le.scaler.mean_.copy(), le.scaler.scale_.copy()
    for i in le.categorical_features: mu[i], sd[i] = 0.0, 1.0            # categoricals enter LIME as 0/1 "equals instance value"
    z = (row - mu) / sd; z[list(le.categorical_features)] = 1.0
    contrib = w * z                                                    # LIME local contribution (additive, same sense as SHAP)
    lime_local_pred = float(exp.local_pred[0]) if hasattr(exp.local_pred, "__len__") else float(exp.local_pred)
    # ---------------- agreement ----------------
    def top(v, k=3): return list(np.argsort(-np.abs(v))[:k])
    ts, tl = top(phi), top(contrib); shared = sorted(set(ts) & set(tl))
    wl = top(w); shared_w = sorted(set(ts) & set(wl))
    dir_agree = float(np.mean([np.sign(phi[i]) == np.sign(contrib[i]) for i in shared])) if shared else np.nan
    from scipy.stats import spearmanr
    return dict(
        margin=f_x, prob=float(sigmoid(f_x)),
        shap=dict(values=phi, base=base, recon=float(recon), abs_err=float(abs(recon - f_x)), base_prob=float(sigmoid(base))),
        lime=dict(weights=w, contrib=contrib, fidelity=float(exp.score), local_pred=lime_local_pred, intercept=float(exp.intercept[1]) if 1 in exp.intercept else float(list(exp.intercept.values())[0]),
                  abs_gap=float(abs(lime_local_pred - f_x)), z=z),
        agree=dict(top3_shap=[FEATURES[i] for i in ts], top3_lime=[FEATURES[i] for i in tl], shared=[FEATURES[i] for i in shared],
                   top3_agreement=len(shared) / 3, directional=dir_agree, top3_agreement_rawweights=len(shared_w) / 3,
                   spearman_all=float(spearmanr(np.abs(phi), np.abs(contrib))[0])),
        values=row)

def lime_fidelity_only(x_proc, model, lime_exp, seed): return explain  # (kept for clarity; see evaluate_explanations)

if __name__ == "__main__": build_artifacts()
