"""EDA figures + summary numbers. python -m src.eda"""
import json, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
from .common import *
ROOT = Path(__file__).resolve().parents[1]; FIG = ROOT / "reports" / "figures"
raw = load_raw(ROOT / "data" / "LCI_DATASET.csv"); n0 = len(raw); allnan = int(raw.isna().all().sum())
df = clean(raw).drop_duplicates(); out = dict(rows_raw=n0, cols_raw=raw.shape[1], all_missing_cols=allnan, dup_removed=n0 - len(df), rows=len(df),
    pos_rate=float(df[TARGET].mean()), cols_gt50pct_nonnull=int((raw.notna().mean() > .5).sum()), n_features=len(FEATURES), neg_age=int((raw.Business_Age < 0).sum()))
d = df[FEATURES + [TARGET]]
out["missing_pct"] = (d[FEATURES].isna().mean() * 100).round(1).loc[lambda s: s > 0].to_dict()
out["rate_by_has_fin"] = d.groupby("Has_financial_statements")[TARGET].mean().round(3).to_dict()
out["rate_by_vat"] = d.groupby("IsRegisteredVATregister")[TARGET].mean().round(3).to_dict()
q = pd.qcut(d.Number_of_Employees, 5, duplicates="drop"); out["rate_by_emp_quintile"] = {str(k): round(v, 3) for k, v in d.groupby(q, observed=True)[TARGET].mean().items()}
out["rate_by_county"] = d.groupby("County")[TARGET].agg(["mean", "size"]).round(3).sort_values("mean").to_dict("index")
out["median_employees"] = float(d.Number_of_Employees.median()); out["median_age"] = float(d.Business_Age.median())
json.dump(out, open(ROOT / "experiments" / "eda_summary.json", "w"), indent=1, default=str)
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
ax[0].bar(["Compliant", "Non-compliant"], d[TARGET].value_counts().sort_index().values, color=["#2dd4bf", "#f97316"]); ax[0].set_title("Target balance (n=%d)" % len(d))
m = (d[NUM_FEATURES + CAT_FEATURES].isna().mean() * 100).sort_values(ascending=False).head(10); ax[1].barh(m.index[::-1], m.values[::-1], color="#6366f1"); ax[1].set_title("% missing (top 10 features)"); ax[1].tick_params(labelsize=7)
r = d.groupby(q, observed=True)[TARGET].mean(); ax[2].plot(range(len(r)), r.values, "o-", color="#f97316"); ax[2].set_xticks(range(len(r))); ax[2].set_xticklabels([str(i)[:12] for i in r.index], rotation=25, fontsize=7); ax[2].set_title("Non-compliance rate by employee quintile")
plt.tight_layout(); plt.savefig(FIG / "eda_overview.png", dpi=150)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6)); ax[0].hist(np.log10(d.Number_of_Employees), bins=40, color="#38bdf8"); ax[0].set_title("log10(Number of employees)")
ax[1].hist(np.sign(d.Total_revenue.dropna()) * np.log10(1 + d.Total_revenue.dropna().abs()), bins=60, color="#a78bfa"); ax[1].set_title("signed log10(Total revenue): heavy tails")
plt.tight_layout(); plt.savefig(FIG / "eda_distributions.png", dpi=150)
print(json.dumps(out, indent=1, default=str)[:2600])
