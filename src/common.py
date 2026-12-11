"""Shared feature definitions + stateless cleaning + fitted preprocessing.
Every fitted step (imputation, encoding) lives in `Preprocessor` and is fit on TRAIN ONLY."""
import numpy as np, pandas as pd

TARGET = "NonCompliance"
SEED = 42

CAT_FEATURES = ["Industry_Code", "County", "IsRegisteredVATregister", "IsRegisteredEmploymentregister"]
NUM_FEATURES = [
    "Business_Age", "Number_of_Employees",
    "Payroll_cost", "Public_fees_owed", "Total_revenue", "Total_receivables", "Total_current_liabilities",
    "Total_costs", "Total_current_assets", "Total_debt", "TOTAL_ASSETS", "Total_equity", "Total_fixed_assets",
    "Accounts_payable", "Other_operating_cost", "Bank_deposits__cash_and_the_like", "Total_financial_revenues",
    "Depreciation_of_fixed_assets_and_intangible_assets", "Total_retained_earnings", "Cost_of_goods",
    "Tax_payable", "Deferred_tax", "Total_long_term_debt",
]
FLAG_FEATURES = ["Has_financial_statements"]       # 1 if the firm's annual accounts are available
FINANCIAL = NUM_FEATURES[2:]
FEATURES = CAT_FEATURES + NUM_FEATURES + FLAG_FEATURES

NICE = {c: c.replace("__", " ").replace("_", " ").strip() for c in FEATURES}
NICE.update({"TOTAL_ASSETS": "Total assets", "Number_of_Employees": "Number of employees",
             "IsRegisteredVATregister": "Registered in VAT register",
             "IsRegisteredEmploymentregister": "Registered in employment register",
             "Industry_Code": "Industry code (NACE division)", "Has_financial_statements": "Annual accounts available"})


def load_raw(path):
    df = pd.read_csv(path, encoding="utf-8-sig")
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Row-wise, stateless cleaning (cannot leak): safe to apply before the split."""
    df = df.copy()
    df["County"] = df["County"].map(lambda s: s.encode("latin1").decode("utf8") if isinstance(s, str) and "Ã" in s else s)
    for c in ["IsRegisteredVATregister", "IsRegisteredEmploymentregister"]:
        df[c] = df[c].replace({"Not specified": np.nan})
    df["Industry_Code"] = df["Industry_Code"].astype("Int64").astype(str)
    df.loc[df["Business_Age"] < 0, "Business_Age"] = np.nan          # impossible negative ages
    if "Has_financial_statements" not in df:
        df["Has_financial_statements"] = df["Total_revenue"].notna().astype(int)
    return df


class Preprocessor:
    """median-impute numerics, 'Unknown' for missing categoricals, ordinal-encode categoricals.
    Output columns == FEATURES, so SHAP/LIME attributions map 1:1 to the user's input fields."""
    def fit(self, X):
        self.medians_ = X[NUM_FEATURES].median()
        self.categories_ = {c: sorted(X[c].fillna("Unknown").astype(str).unique(), key=lambda v: (not v.isdigit(), int(v) if v.isdigit() else 0, v))
                            for c in CAT_FEATURES}
        for c in CAT_FEATURES:
            if "Unknown" not in self.categories_[c]: self.categories_[c].append("Unknown")
        return self
    def transform(self, X):
        out = pd.DataFrame(index=X.index)
        for c in CAT_FEATURES:
            m = {v: i for i, v in enumerate(self.categories_[c])}
            out[c] = X[c].fillna("Unknown").astype(str).map(m).fillna(m["Unknown"]).astype(int)
        for c in NUM_FEATURES:
            out[c] = X[c].astype(float).fillna(self.medians_[c])
        out["Has_financial_statements"] = X["Has_financial_statements"].astype(int)
        return out[FEATURES]
    def fit_transform(self, X): return self.fit(X).transform(X)
