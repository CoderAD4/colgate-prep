import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

m = pd.read_csv("data/model_table.csv").sort_values(["PRODUCT_ID", "WEEK_NO"]).reset_index(drop=True)
w_all = pd.read_csv("data/weekly_sku.csv")                 # ALL SKUs in the commodity (Day 2)
prod = pd.read_csv("data/product.csv")[["PRODUCT_ID", "MANUFACTURER", "BRAND"]].drop_duplicates("PRODUCT_ID")

season = "sin1 + cos1 + sin2 + cos2 + trend"

# ---------- 1. Relative price per SKU (makes different pack sizes comparable) ----------
w_all = w_all[(w_all.units > 0) & (w_all.asp > 0)].copy()
w_all["rel_price"] = w_all.asp / w_all.groupby("PRODUCT_ID").asp.transform("median")

rp = w_all.pivot_table(index="WEEK_NO", columns="PRODUCT_ID", values="rel_price") 
weight = w_all.groupby("PRODUCT_ID").sales.sum()            
manu = prod.set_index("PRODUCT_ID").MANUFACTURER.reindex(rp.columns)
print("SKUs in commodity:", rp.shape[1], "| manufacturers:", manu.nunique())


def group_index(pid, same_manufacturer):
    cols = [c for c in rp.columns
            if c != pid and ((manu[c] == manu[pid]) == same_manufacturer)]
    if not cols:
        return pd.Series(np.nan, index=rp.index)
    vals = rp[cols]
    wts = vals.notna().mul(weight[cols], axis=1)
    return (vals.fillna(0) * wts).sum(axis=1) / wts.sum(axis=1).replace(0, np.nan)


rows = []
for pid in m.PRODUCT_ID.unique():
    sib, comp = group_index(pid, True), group_index(pid, False)
    rows.append(pd.DataFrame({"PRODUCT_ID": pid, "WEEK_NO": rp.index,
                              "sib_idx": sib.values, "comp_idx": comp.values}))
x = pd.concat(rows)
m = m.merge(x, on=["PRODUCT_ID", "WEEK_NO"], how="left")

print("share of rows with no sibling index:", round(m.sib_idx.isna().mean(), 3),
      "| no competitor index:", round(m.comp_idx.isna().mean(), 3))
m["ln_sib_price"] = np.log(m.sib_idx).fillna(0)
m["ln_comp_price"] = np.log(m.comp_idx).fillna(0)

print("\nCorrelations with ln_price (within the table):")
print(m[["ln_price", "ln_sib_price", "ln_comp_price", "promo_flag"]].corr()["ln_price"].round(2))

# ---------- 2. Pooled model: regular vs promoted elasticity + cross-price ----------
formula = (f"ln_units ~ ln_price + ln_price_x_promo + promo_flag + display_share + mailer_share"
           f" + ln_sib_price + ln_comp_price + {season} + C(PRODUCT_ID)")
res = smf.ols(formula, data=m).fit(cov_type="cluster", cov_kwds={"groups": m.PRODUCT_ID})

reg = res.params["ln_price"]
inter = res.params["ln_price_x_promo"]
prom_test = res.t_test("ln_price + ln_price_x_promo = 0")
print("\n=== Pooled OLS (SKU fixed effects, clustered SEs) ===")
print("regular price elasticity (no promo):", round(reg, 3),
      "| 95% CI:", res.conf_int().loc["ln_price"].round(3).tolist())
print("interaction (promo shift in slope):", round(inter, 3),
      "| p =", round(res.pvalues["ln_price_x_promo"], 3))
print("promoted price elasticity:", round(float(prom_test.effect[0]), 3),
      "| 95% CI:", np.array(prom_test.conf_int()).round(3).tolist()[0])
print("cross-price, own portfolio (siblings):", round(res.params["ln_sib_price"], 3),
      "| p =", round(res.pvalues["ln_sib_price"], 3))
print("cross-price, competitors:", round(res.params["ln_comp_price"], 3),
      "| p =", round(res.pvalues["ln_comp_price"], 3))

# ---------- 3. Poisson check on raw counts ----------
glm_formula = formula.replace("ln_units", "units")
glm = smf.glm(glm_formula, data=m, family=sm.families.Poisson()).fit(
    cov_type="cluster", cov_kwds={"groups": m.PRODUCT_ID})
g_prom = glm.t_test("ln_price + ln_price_x_promo = 0")
print("\n=== Poisson check ===")
print("regular:", round(glm.params["ln_price"], 3),
      "| promoted:", round(float(g_prom.effect[0]), 3),
      "| sibling:", round(glm.params["ln_sib_price"], 3),
      "| competitor:", round(glm.params["ln_comp_price"], 3))

# ---------- 4. Baseline vs incremental sales preview (feeds Week 2) ----------
promo_rows = m[m.promo_flag == 1].copy()
cf = promo_rows.copy()
cf["promo_flag"], cf["ln_price_x_promo"] = 0, 0
cf["ln_price"] = np.log(cf.base_price)
typ = m[m.promo_flag == 0].groupby("PRODUCT_ID")[["display_share", "mailer_share"]].mean()
cf["display_share"] = cf.PRODUCT_ID.map(typ.display_share).fillna(0)
cf["mailer_share"]  = cf.PRODUCT_ID.map(typ.mailer_share).fillna(0)
actual_hat = res.predict(promo_rows)
baseline_hat = res.predict(cf)
uplift = (np.exp(actual_hat) / np.exp(baseline_hat) - 1)
print("\nPromo weeks:", len(promo_rows), "| median model uplift vs baseline:",
      round(float(uplift.median()) * 100, 1), "%")

m.to_csv("data/model_table_v2.csv", index=False)

# ---------- Notes (fill in) ----------
# Regular elasticity / promoted elasticity: ... / ...
# Cross-price: siblings ..., competitors ...
# Is the promoted elasticity statistically different from regular? (interaction p-value) ...
