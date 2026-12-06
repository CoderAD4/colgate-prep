import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd

MIN_WEEKS = 60        
MIN_PROMO_WEEKS = 5    
MIN_PRICE_CV = 0.03    
TOP_N = 20     
MIN_AVG_UNITS = 10        

df = pd.read_csv("data/weekly_sku_base.csv")
causal = pd.read_csv("data/weekly_sku_causal.csv")
df = df.merge(causal, on=["PRODUCT_ID", "WEEK_NO"], how="left")
BASE_Q = 0.80            
HALF_WINDOW = 6          
PROMO_THRESHOLD = 0.10  

def rebuild_base(g):
    g = g.sort_values("WEEK_NO").set_index("WEEK_NO")
    full = g.reindex(range(g.index.min(), g.index.max() + 1))
    base = full.asp.rolling(2 * HALF_WINDOW + 1, center=True, min_periods=5).quantile(BASE_Q)
    g["base_price"] = base.reindex(g.index)
    return g.reset_index()

df = df.groupby("PRODUCT_ID", group_keys=False).apply(rebuild_base)
df["discount_pct"] = (1 - df.asp / df.base_price).clip(lower=0)
df["promo_flag"] = (df.discount_pct >= PROMO_THRESHOLD).astype(int)
print("promo share after fix:", round(df.promo_flag.mean(), 3))
df[["display_share", "mailer_share"]] = df[["display_share", "mailer_share"]].fillna(0)
df = df[["PRODUCT_ID", "WEEK_NO", "units", "sales", "asp", "base_price",
         "discount_pct", "promo_flag", "display_share", "mailer_share"]]


# ---------- 1. Fill missing weeks (full 1..102 grid per SKU) ----------
all_weeks = pd.RangeIndex(1, 103, name="WEEK_NO")
parts = []
for pid, g in df.groupby("PRODUCT_ID"):
    g = g.set_index("WEEK_NO").reindex(all_weeks)
    g["PRODUCT_ID"] = pid
    g["sold"] = g.units.notna().astype(int)      # 1 = SKU had sales that week
    g["units"] = g.units.fillna(0)
    g["sales"] = g.sales.fillna(0)
    parts.append(g.reset_index())
panel = pd.concat(parts, ignore_index=True)

# ---------- 2. SKU eligibility filters ----------
stats = (panel[panel.sold == 1].groupby("PRODUCT_ID")
         .agg(weeks=("WEEK_NO", "nunique"),
              promo_weeks=("promo_flag", "sum"),
              price_cv=("asp", lambda s: s.std() / s.mean()),
              total_sales=("sales", "sum"),
              avg_units=("units", "mean")))
keep = stats[(stats.weeks >= MIN_WEEKS) &
             (stats.promo_weeks >= MIN_PROMO_WEEKS) &
             (stats.price_cv >= MIN_PRICE_CV) &
             (stats.avg_units >= MIN_AVG_UNITS)]
keep = keep.sort_values("total_sales", ascending=False).head(TOP_N)
print("SKUs total:", stats.shape[0], "| kept:", keep.shape[0])
print(keep)

# ---------- 3. Modeling rows: only weeks with sales and valid prices ----------
m = panel[panel.PRODUCT_ID.isin(keep.index) & (panel.sold == 1)].copy()
m = m[(m.units > 0) & (m.asp > 0) & (m.base_price > 0)]

# ---------- 4. Log variables ----------
m["ln_units"] = np.log(m.units)
m["ln_price"] = np.log(m.asp)
m["ln_base_price"] = np.log(m.base_price)

# ---------- 5. Seasonality and trend ----------
m["woy"] = (m.WEEK_NO - 1) % 52 + 1
for k in (1, 2):
    m[f"sin{k}"] = np.sin(2 * np.pi * k * m.woy / 52)
    m[f"cos{k}"] = np.cos(2 * np.pi * k * m.woy / 52)
m["trend"] = m.WEEK_NO / 102

# ---------- 6. Promo interaction (for promoted elasticity, Day 8) ----------
m["ln_price_x_promo"] = m.ln_price * m.promo_flag

# ---------- 7. Validation ----------
print(m.isna().sum()[lambda s: s > 0])
print("rows:", len(m), "| SKUs:", m.PRODUCT_ID.nunique())
print("promo share:", round(m.promo_flag.mean(), 3))
print(m[["units", "asp", "base_price", "discount_pct"]].describe())
print("duplicate (SKU, week):", m.duplicated(["PRODUCT_ID", "WEEK_NO"]).sum()) 
print("corr(ln_price, promo_flag):", round(m.ln_price.corr(m.promo_flag), 3))

m.to_csv("data/model_table.csv", index=False)