import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.stattools import durbin_watson
from statsmodels.stats.diagnostic import het_breuschpagan
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

m = pd.read_csv("data/model_table.csv").sort_values(["PRODUCT_ID", "WEEK_NO"]).reset_index(drop=True)

season = "sin1 + cos1 + sin2 + cos2 + trend"
CONTROLS_MAIN = "promo_flag + display_share + mailer_share"   # main specification
CONTROLS_ALT  = "display_share + mailer_share"                # robustness: no price-derived promo flag
controls = CONTROLS_MAIN


def pooled_ols(ctrl):
    """Pooled log-log OLS with SKU fixed effects, SEs clustered by SKU."""
    model = smf.ols(f"ln_units ~ ln_price + {ctrl} + {season} + C(PRODUCT_ID)", data=m)
    return model, model.fit(cov_type="cluster", cov_kwds={"groups": m.PRODUCT_ID})


# ---------- 1. Pooled model (main specification) ----------
pooled, res = pooled_ols(controls)
keep = ["ln_price", "promo_flag", "display_share", "mailer_share",
        "sin1", "cos1", "sin2", "cos2", "trend"]
print(res.params[keep].round(3))
print("pooled elasticity:", round(res.params["ln_price"], 3),
      "| 95% CI:", res.conf_int().loc["ln_price"].round(3).tolist())
print("R2:", round(res.rsquared, 3), "| n:", int(res.nobs))

# ---------- 1b. Poisson check on raw counts ----------
glm = smf.glm(f"units ~ ln_price + {controls} + {season} + C(PRODUCT_ID)",
              data=m, family=sm.families.Poisson()).fit(
              cov_type="cluster", cov_kwds={"groups": m.PRODUCT_ID})
print("Poisson elasticity:", round(glm.params["ln_price"], 3),
      glm.conf_int().loc["ln_price"].round(3).tolist())

# ---------- 1c. Robustness: pooled OLS without promo_flag ----------
_, res_alt = pooled_ols(CONTROLS_ALT)
print("without promo_flag | elasticity:", round(res_alt.params["ln_price"], 3),
      res_alt.conf_int().loc["ln_price"].round(3).tolist())


# ---------- 2. Per-SKU elasticities ----------
def per_sku(ctrl):
    rows = []
    for pid, g in m.groupby("PRODUCT_ID"):
        r = smf.ols(f"ln_units ~ ln_price + {ctrl} + {season}", data=g).fit(
            cov_type="HAC", cov_kwds={"maxlags": 4})
        row = {"PRODUCT_ID": pid, "n": len(g),
               "elasticity": r.params["ln_price"],
               "se": r.bse["ln_price"],
               "p": r.pvalues["ln_price"],
               "r2": r.rsquared}
        if "promo_flag" in r.params.index:
            row["promo_coef"] = r.params["promo_flag"]
            row["promo_lift_pct"] = (np.exp(r.params["promo_flag"]) - 1) * 100
        rows.append(row)
    return pd.DataFrame(rows)


sku = per_sku(controls)
sku_alt = per_sku(CONTROLS_ALT)[["PRODUCT_ID", "elasticity", "p"]].rename(
    columns={"elasticity": "elast_no_promo", "p": "p_no_promo"})
sku = sku.merge(sku_alt, on="PRODUCT_ID")

# price/promo collinearity per SKU, and a reliability flag
corr = (m.groupby("PRODUCT_ID")
          .apply(lambda g: g.ln_price.corr(g.promo_flag), include_groups=False)
          .rename("corr_price_promo").reset_index())
sku = sku.merge(corr, on="PRODUCT_ID")
sku["reliable"] = ((sku.elasticity < 0) & (sku.p < 0.05) & (sku.corr_price_promo.abs() < 0.9))
sku = sku.sort_values("elasticity")

print(sku.round(3).to_string(index=False))
print("negative elasticity:", int((sku.elasticity < 0).sum()), "of", len(sku))
print("negative AND significant at 5%:", int(((sku.elasticity < 0) & (sku.p < 0.05)).sum()), "of", len(sku))
print("reliable SKUs (negative, significant, |corr(price, promo)| < 0.9):",
      int(sku.reliable.sum()), "of", len(sku))
print("median elasticity, reliable SKUs:", round(sku.loc[sku.reliable, "elasticity"].median(), 3))
sku.to_csv("data/sku_elasticities.csv", index=False)

# ---------- 3. Residual diagnostics on the pooled model ----------
m["resid"] = res.resid
m["fitted"] = res.fittedvalues
print("Durbin-Watson:", round(durbin_watson(res.resid), 2))        # ~2 = no autocorrelation
bp = het_breuschpagan(res.resid, pooled.exog)
print("Breusch-Pagan p-value:", round(bp[1], 4))                   # ~0 = heteroskedasticity (handled by robust SEs)

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].scatter(m.fitted, m.resid, s=6, alpha=.4)
ax[0].axhline(0, c="r")
ax[0].set(title="Residuals vs fitted", xlabel="fitted", ylabel="residual")
sm.qqplot(m.resid, line="s", ax=ax[1])
ax[1].set_title("Q-Q plot")
ax[2].hist(sku.elasticity, bins=10)
ax[2].axvline(0, c="r")
ax[2].set(title="SKU elasticities", xlabel="elasticity")
plt.tight_layout()
plt.savefig("day6_diagnostics.png", dpi=120)

# ---------- Notes (fill in with your numbers) ----------
# Pooled elasticity (OLS, SKU FE, clustered SEs): -2.537, 95% CI [-3.021, -2.053]
# Poisson check: -2.568 [-3.019, -2.118]; without promo_flag: -2.420 [-2.787, -2.052]
# Adding display/mailer controls moved the estimate from -3.655 to -2.537 (omitted-variable bias).
# Heteroskedasticity (BP p ~ 0) comes from low-volume, integer-valued weeks; handled with
# cluster-robust (pooled) and HAC (per-SKU) standard errors. Point estimates are unaffected.
# Unreliable SKUs: 879755 and 1085604 (corr(price, promo) = -0.94), 947798 (positive elasticity),
# 1053690 and 893501 (insignificant).