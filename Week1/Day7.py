import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.linear_model import RidgeCV, LassoCV
from sklearn.preprocessing import StandardScaler

m = pd.read_csv("data/model_table.csv").sort_values(["PRODUCT_ID", "WEEK_NO"]).reset_index(drop=True)

features = ["ln_price", "promo_flag", "display_share", "mailer_share",
            "sin1", "cos1", "sin2", "cos2", "trend"]
HOLDOUT_START = 90          # weeks >= 90 are the final holdout (~13 weeks)

# ---------- 1. Time-based train / holdout split ----------
train = m[m.WEEK_NO < HOLDOUT_START].copy()
test = m[(m.WEEK_NO >= HOLDOUT_START) & m.PRODUCT_ID.isin(train.PRODUCT_ID)].copy()
print("train rows:", len(train), "| holdout rows:", len(test))

# ---------- 2. Within-SKU demeaning (equivalent to SKU fixed effects) ----------
# Means come from the TRAIN set only, so nothing from the holdout leaks into the fit.
cols = features + ["ln_units"]
means = train.groupby("PRODUCT_ID")[cols].mean()

def demean(df):
    return df[cols].reset_index(drop=True) - means.loc[df.PRODUCT_ID, cols].reset_index(drop=True)

tr, te = demean(train), demean(test)
Xtr, ytr = tr[features], tr["ln_units"]
Xte, yte = te[features], te["ln_units"]

# ---------- 3. VIF (multicollinearity) ----------
Xv = sm.add_constant(Xtr)
vif = pd.DataFrame({"feature": features,
                    "VIF": [variance_inflation_factor(Xv.values, i + 1) for i in range(len(features))]})
print("\nVIF (rule of thumb: >5 moderate, >10 severe)")
print(vif.round(2).to_string(index=False))
print("\nCorrelation of ln_price with other regressors (within-SKU):")
print(Xtr.corr()["ln_price"].drop("ln_price").round(2))

# ---------- 4. OLS baseline ----------
ols = sm.OLS(ytr, Xtr).fit(cov_type="cluster", cov_kwds={"groups": train.PRODUCT_ID.values})
ols_coef = ols.params
print("\nOLS elasticity:", round(ols_coef["ln_price"], 3),
      "| 95% CI:", ols.conf_int().loc["ln_price"].round(3).tolist())

# ---------- 5. Ridge and Lasso with time-based expanding-window CV ----------
# Fold k: train on weeks before a cut-off, validate on the next 12 weeks.
wk = train.WEEK_NO.reset_index(drop=True)
splits = []
for cut in (52, 64, 76):
    tr_idx = np.where(wk < cut)[0]
    va_idx = np.where((wk >= cut) & (wk < cut + 12))[0]
    splits.append((tr_idx, va_idx))

scaler = StandardScaler(with_mean=False).fit(Xtr)       # data is already demeaned
Xtr_s, Xte_s = scaler.transform(Xtr), scaler.transform(Xte)

ridge = RidgeCV(alphas=np.logspace(-3, 3, 60), cv=splits, fit_intercept=False,
                scoring="neg_mean_squared_error").fit(Xtr_s, ytr)
lasso = LassoCV(alphas=np.logspace(-4, 0, 60), cv=splits, fit_intercept=False,
                max_iter=50000).fit(Xtr_s, ytr)

# convert standardized coefficients back to the original scale (ln_price coef = elasticity)
ridge_coef = pd.Series(ridge.coef_ / scaler.scale_, index=features)
lasso_coef = pd.Series(lasso.coef_ / scaler.scale_, index=features)
print("\nRidge alpha:", round(ridge.alpha_, 4), "| Lasso alpha:", round(lasso.alpha_, 5))

# ---------- 6. Compare coefficients ----------
coefs = pd.DataFrame({"OLS": ols_coef, "Ridge": ridge_coef, "Lasso": lasso_coef})
print("\nCoefficients (original scale)")
print(coefs.round(3))
print("\nFeatures zeroed by Lasso:", [f for f in features if lasso_coef[f] == 0] or "none")
coefs.to_csv("data/day7_coefficients.csv")

# ---------- 7. Holdout accuracy (last ~13 weeks, never used for fitting or alpha choice) ----------
def rmse(pred):
    return float(np.sqrt(np.mean((yte.values - pred) ** 2)))

results = pd.DataFrame({
    "model": ["OLS", "Ridge", "Lasso"],
    "holdout_RMSE": [rmse(Xte.values @ ols_coef.values),
                     rmse(Xte_s @ ridge.coef_),
                     rmse(Xte_s @ lasso.coef_)],
    "elasticity": [ols_coef["ln_price"], ridge_coef["ln_price"], lasso_coef["ln_price"]],
})
print("\nHoldout comparison")
print(results.round(3).to_string(index=False))
print("RMSE of predicting 0 (SKU-mean baseline):", round(rmse(np.zeros(len(yte))), 3))

# ---------- Notes (fill in with your numbers) ----------
# Max VIF: ...   (any feature above 5?)
# OLS / Ridge / Lasso elasticity: ... / ... / ...
# Holdout RMSE: OLS ... Ridge ... Lasso ...
# Lasso zeroed: ...