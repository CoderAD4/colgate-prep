import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd

COMMODITY = "SOFT DRINKS"   # same as Day 2

# ---------- 1. Weekly SKU aggregation in pandas ----------
tx   = pd.read_csv("data/transaction_data.csv")
prod = pd.read_csv("data/product.csv")

cat = tx.merge(prod[["PRODUCT_ID", "COMMODITY_DESC"]], on="PRODUCT_ID", how="inner")
cat = cat[cat.COMMODITY_DESC == COMMODITY]

w = (cat.groupby(["PRODUCT_ID", "WEEK_NO"], as_index=False)
        .agg(units=("QUANTITY", "sum"),
             sales=("SALES_VALUE", "sum"),
             retail_disc=("RETAIL_DISC", "sum"),
             coupon_match_disc=("COUPON_MATCH_DISC", "sum")))
w["asp"] = w.sales / w.units.replace(0, np.nan)

# ---------- 2. Reconcile against the SQL output (Day 2) ----------
sql_w = pd.read_csv("data/weekly_sku.csv")
print("rows  pandas vs sql:", len(w), len(sql_w))
print("units pandas vs sql:", w.units.sum(), sql_w.units.sum())
print("sales pandas vs sql:", round(w.sales.sum(), 2), round(sql_w.sales.sum(), 2))

m = w.merge(sql_w, on=["PRODUCT_ID", "WEEK_NO"], how="outer",
            suffixes=("_pd", "_sql"), indicator=True)
print(m["_merge"].value_counts())
both = m[m["_merge"] == "both"]
for col in ["units", "sales", "retail_disc", "coupon_match_disc", "asp"]:
    ok = np.isclose(both[f"{col}_pd"], both[f"{col}_sql"], equal_nan=True, atol=1e-6)
    print(f"{col}: mismatches = {(~ok).sum()}")

# ---------- 3. Window logic in pandas (Day 3) ----------
w = w.sort_values(["PRODUCT_ID", "WEEK_NO"]).reset_index(drop=True)

w["prev_asp"] = w.groupby("PRODUCT_ID").asp.shift(1)
w["asp_wow"]  = w.asp / w.prev_asp - 1

def week_windows(g):
    full = pd.RangeIndex(g.WEEK_NO.min(), g.WEEK_NO.max() + 1, name="WEEK_NO")
    g = g.set_index("WEEK_NO").reindex(full)
    g["units_4wk_avg"] = g.units.rolling(4, min_periods=1).mean()
    shelf = (g.sales - g.retail_disc - g.coupon_match_disc) / g.units
    shelf = shelf.where(g.units > 0)
    g["shelf_price"] = shelf
    g["base_price"]  = shelf.rolling(13, center=True, min_periods=1).max()
    g["PRODUCT_ID"] = g.PRODUCT_ID.iloc[0] if g.PRODUCT_ID.notna().any() else np.nan
    return g.reset_index()

full = (w.groupby("PRODUCT_ID", group_keys=False)
          .apply(week_windows)
          .dropna(subset=["units"]))
full["PRODUCT_ID"] = full.PRODUCT_ID.astype(int)

pdb = full[full.units > 0].copy()
pdb["discount_pct"] = 1 - pdb.asp / pdb.base_price
pdb["promo_flag"]   = (pdb.discount_pct >= 0.05).astype(int)

# ---------- 4. Reconcile base price and promo flag against SQL ----------
sql_b = pd.read_csv("data/weekly_sku_base.csv")
c = pdb.merge(sql_b, on=["PRODUCT_ID", "WEEK_NO"], suffixes=("_pd", "_sql"), how="outer", indicator=True)
print(c["_merge"].value_counts())
b = c[c["_merge"] == "both"]
print("base_price mismatches:", (~np.isclose(b.base_price_pd, b.base_price_sql, atol=1e-6)).sum())
print("promo_flag mismatches:", (b.promo_flag_pd != b.promo_flag_sql).sum())
print("promo share pandas / sql:", pdb.promo_flag.mean(), sql_b.promo_flag.mean())