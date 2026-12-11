"""Train + tune + evaluate. Run:  python -m src.train
Protocol: stratified 80/20 split -> all tuning with 5-fold CV on the 80% TRAIN part only -> test set touched once."""
import json, time, warnings, joblib, numpy as np, pandas as pd, optuna
from pathlib import Path
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (roc_auc_score, average_precision_score, accuracy_score, f1_score, balanced_accuracy_score,
                             brier_score_loss, log_loss, roc_curve, precision_recall_curve, confusion_matrix)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from .common import *

warnings.filterwarnings("ignore"); optuna.logging.set_verbosity(optuna.logging.WARNING)
ROOT = Path(__file__).resolve().parents[1]
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

def metrics(y, p, thr=0.5):
    yh = (p >= thr).astype(int)
    return dict(roc_auc=roc_auc_score(y, p), pr_auc=average_precision_score(y, p), accuracy=accuracy_score(y, yh),
                balanced_acc=balanced_accuracy_score(y, yh), f1=f1_score(y, yh), brier=brier_score_loss(y, p), log_loss=log_loss(y, p))


EXP = ROOT / "experiments"

def prepare():
    raw = clean(load_raw(ROOT / "data" / "LCI_DATASET.csv")).drop_duplicates()
    df = raw[FEATURES + [TARGET]].reset_index(drop=True)
    df.to_csv(ROOT / "data" / "lci_model_data.csv", index=False)
    Xtr_raw, Xte_raw, ytr, yte = train_test_split(df[FEATURES], df[TARGET], test_size=0.2, stratify=df[TARGET], random_state=SEED)
    pre = Preprocessor().fit(Xtr_raw)                     # fit on TRAIN only
    return df, Xtr_raw, Xte_raw, ytr, yte, pre, pre.transform(Xtr_raw), pre.transform(Xte_raw)

def lr_pipe(C):
    ct = ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore", min_frequency=20), CAT_FEATURES),
                            ("n", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), NUM_FEATURES + FLAG_FEATURES)])
    return Pipeline([("ct", ct), ("m", LogisticRegression(C=C, max_iter=2000))])

MK = {"RandomForest": lambda p: RandomForestClassifier(**p, n_jobs=1, random_state=SEED),
      "XGBoost": lambda p: XGBClassifier(**p, n_jobs=1, random_state=SEED, eval_metric="logloss", tree_method="hist"),
      "LightGBM": lambda p: LGBMClassifier(**p, n_jobs=1, random_state=SEED, verbose=-1)}
SP = {"RandomForest": lambda t: dict(n_estimators=t.suggest_int("n_estimators", 100, 250, step=50), max_depth=t.suggest_int("max_depth", 4, 16),
                           min_samples_leaf=t.suggest_int("min_samples_leaf", 3, 30), max_features=t.suggest_float("max_features", 0.2, 0.7)),
      "XGBoost": lambda t: dict(n_estimators=t.suggest_int("n_estimators", 100, 600, step=50), max_depth=t.suggest_int("max_depth", 2, 7),
                            learning_rate=t.suggest_float("learning_rate", 0.01, 0.2, log=True), subsample=t.suggest_float("subsample", 0.6, 1.0),
                            colsample_bytree=t.suggest_float("colsample_bytree", 0.5, 1.0), min_child_weight=t.suggest_int("min_child_weight", 1, 30),
                            reg_lambda=t.suggest_float("reg_lambda", 0.1, 20, log=True)),
      "LightGBM": lambda t: dict(n_estimators=t.suggest_int("n_estimators", 100, 600, step=50), num_leaves=t.suggest_int("num_leaves", 6, 63),
                            learning_rate=t.suggest_float("learning_rate", 0.01, 0.2, log=True), subsample=t.suggest_float("subsample", 0.6, 1.0), subsample_freq=1,
                            colsample_bytree=t.suggest_float("colsample_bytree", 0.5, 1.0), min_child_samples=t.suggest_int("min_child_samples", 10, 100),
                            reg_lambda=t.suggest_float("reg_lambda", 0.1, 20, log=True))}

def stage_tune(name, n_trials, budget_s=250):
    """Resumable Optuna search (SQLite storage). Objective = 5-fold CV ROC-AUC on TRAIN only."""
    EXP.mkdir(exist_ok=True)
    _, Xtr_raw, _, ytr, _, _, Xtr, _ = prepare(); t0 = time.time()
    if name == "LogisticRegression":
        rows = []
        for C in [0.001, 0.01, 0.1, 1, 10]:
            s = cross_val_score(lr_pipe(C), Xtr_raw, ytr, cv=cv, scoring="roc_auc"); rows.append(dict(model=name, params=json.dumps({"C": C}), cv_auc=s.mean(), cv_std=s.std(), note="grid"))
        pd.DataFrame(rows).to_csv(EXP / "trials_LogisticRegression.csv", index=False); print(pd.DataFrame(rows)[["params", "cv_auc"]]); return
    st = optuna.create_study(study_name=name, storage=f"sqlite:///{EXP}/optuna.db", load_if_exists=True, direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    def obj(t):
        p = SP[name](t); s = cross_val_score(MK[name](p), Xtr, ytr, cv=cv, scoring="roc_auc"); t.set_user_attr("cv_std", float(s.std())); return s.mean()
    while len(st.trials) < n_trials and time.time() - t0 < budget_s: st.optimize(obj, n_trials=1)
    print(name, len(st.trials), "trials, best", round(st.best_value, 4), st.best_params)

def stage_final():
    df, Xtr_raw, Xte_raw, ytr, yte, pre, Xtr, Xte = prepare()
    lrt = pd.read_csv(EXP / "trials_LogisticRegression.csv"); b = lrt.sort_values("cv_auc").iloc[-1]; Cbest = json.loads(b.params)["C"]
    lr = lr_pipe(Cbest).fit(Xtr_raw, ytr); log = [lrt]; models = {"LogisticRegression": lr}; summary = []; studies = {}
    summary.append(dict(model="LogisticRegression", cv_auc=b.cv_auc, cv_std=b.cv_std, best_params=b.params))
    for name in MK:
        st = optuna.load_study(study_name=name, storage=f"sqlite:///{EXP}/optuna.db"); studies[name] = st
        log.append(pd.DataFrame([dict(model=name, params=json.dumps(t.params), cv_auc=t.value, cv_std=t.user_attrs.get("cv_std"), note=f"trial {t.number}") for t in st.trials]))
        models[name] = MK[name](st.best_params).fit(Xtr, ytr)
        summary.append(dict(model=name, cv_auc=st.best_value, cv_std=st.best_trial.user_attrs.get("cv_std"), best_params=json.dumps(st.best_params)))
    for r in summary:
        n = r["model"]; p = models[n].predict_proba(Xte_raw if n == "LogisticRegression" else Xte)[:, 1]
        r.update({f"test_{k}": v for k, v in metrics(yte, p).items()})
    summ = pd.DataFrame(summary); print(summ.drop(columns="best_params").round(4).to_string())
    final = summ[summ.model != "LogisticRegression"].sort_values("cv_auc", ascending=False).iloc[0].model; print("FINAL (by CV AUC):", final)
    oof = cross_val_predict(MK[final](studies[final].best_params), Xtr, ytr, cv=cv, method="predict_proba")[:, 1]
    ths = np.linspace(0.3, 0.9, 61); thr = float(ths[np.argmax([balanced_accuracy_score(ytr, oof >= t) for t in ths])])
    pte = models[final].predict_proba(Xte)[:, 1]; plr = lr.predict_proba(Xte_raw)[:, 1]
    rng = np.random.default_rng(SEED); yv = yte.values; aucs = []
    for _ in range(500):
        i = rng.integers(0, len(yv), len(yv)); aucs.append(roc_auc_score(yv[i], pte[i]))
    rep = dict(final_model=final, threshold=thr, test_at_0_5=metrics(yte, pte, 0.5), test_at_tuned=metrics(yte, pte, thr), auc_ci95=[float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))],
               lr_test=metrics(yte, plr), confusion_tuned=confusion_matrix(yte, pte >= thr).tolist(), n_rows=int(len(df)), n_train=int(len(ytr)), n_test=int(len(yte)),
               pos_rate=float(df[TARGET].mean()), best_params=studies[final].best_params, logreg_C=Cbest)
    A = ROOT / "artifacts"; A.mkdir(exist_ok=True)
    joblib.dump(pre, A / "preprocessor.joblib"); joblib.dump(models[final], A / "model.joblib"); joblib.dump(lr, A / "logreg_baseline.joblib")
    joblib.dump(Xtr, A / "X_train_processed.joblib"); joblib.dump(Xte, A / "X_test_processed.joblib"); joblib.dump(yte, A / "y_test.joblib")
    Xte_raw.assign(**{TARGET: yte}).to_csv(ROOT / "data" / "test_set_raw.csv", index=False)
    meta = dict(rep, features=FEATURES, cat_features=CAT_FEATURES, categories=pre.categories_,
                feature_ranges={c: [float(Xtr_raw[c].quantile(.001)), float(Xtr_raw[c].quantile(.999))] for c in NUM_FEATURES}, medians=pre.medians_.to_dict())
    json.dump(meta, open(A / "metadata.json", "w"), indent=2, default=float)
    pd.concat(log).to_csv(EXP / "hyperparameter_trials.csv", index=False); summ.to_csv(EXP / "model_comparison.csv", index=False)
    json.dump(rep, open(EXP / "final_test_report.json", "w"), indent=2, default=float)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for n in models:
        p = models[n].predict_proba(Xte_raw if n == "LogisticRegression" else Xte)[:, 1]
        f, t, _ = roc_curve(yte, p); ax[0].plot(f, t, label=f"{n} ({roc_auc_score(yte, p):.3f})")
        pr, rc, _ = precision_recall_curve(yte, p); ax[1].plot(rc, pr, label=f"{n} ({average_precision_score(yte, p):.3f})")
    ax[0].plot([0, 1], [0, 1], "k--", lw=.8); ax[0].set(title="ROC (held-out test)", xlabel="False positive rate", ylabel="True positive rate")
    ax[1].set(title="Precision-Recall (held-out test)", xlabel="Recall", ylabel="Precision"); ax[1].axhline(yte.mean(), color="k", ls="--", lw=.8)
    [a.legend(fontsize=8) for a in ax]; plt.tight_layout(); plt.savefig(ROOT / "reports/figures/roc_pr_curves.png", dpi=160)
    print(json.dumps({k: v for k, v in rep.items() if k != "best_params"}, indent=1, default=float))

if __name__ == "__main__":
    import sys
    if sys.argv[1] == "tune": stage_tune(sys.argv[2], int(sys.argv[3]))
    else: stage_final()
