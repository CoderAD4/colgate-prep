import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import duckdb
COMMODITY = "SOFT DRINKS"  
con = duckdb.connect()

con.execute("""
CREATE VIEW tx   AS SELECT * FROM read_csv_auto('data/transaction_data.csv');
CREATE VIEW prod AS SELECT * FROM read_csv_auto('data/product.csv');
""")

# 1. Join transactions to product and filter to your commodity
con.execute(f"""
CREATE VIEW cat_tx AS
SELECT t.*, p.BRAND, p.DEPARTMENT, p.COMMODITY_DESC, p.SUB_COMMODITY_DESC
FROM tx t
JOIN prod p USING (PRODUCT_ID)
WHERE p.COMMODITY_DESC = '{COMMODITY}'
""")

# 2. Join integrity checks (fan-out and orphans)
print(con.execute("SELECT COUNT(*) AS rows_after_join FROM cat_tx").df())
print(con.execute(f"""
SELECT COUNT(*) AS tx_rows_for_commodity
FROM tx WHERE PRODUCT_ID IN
  (SELECT PRODUCT_ID FROM prod WHERE COMMODITY_DESC = '{COMMODITY}')
""").df())   

# 3. Weekly aggregation per SKU
con.execute("""
CREATE VIEW weekly_sku AS
SELECT
    PRODUCT_ID,
    WEEK_NO,
    SUM(QUANTITY)                       AS units,
    SUM(SALES_VALUE)                    AS sales,
    SUM(RETAIL_DISC)                    AS retail_disc,
    SUM(COUPON_MATCH_DISC)              AS coupon_match_disc,
    SUM(SALES_VALUE) / NULLIF(SUM(QUANTITY), 0) AS asp
FROM cat_tx
GROUP BY PRODUCT_ID, WEEK_NO
""")

print(con.execute("SELECT * FROM weekly_sku ORDER BY PRODUCT_ID, WEEK_NO LIMIT 10").df())

# 4. Weekly aggregation at commodity level
weekly_cat = con.execute("""
SELECT WEEK_NO,
       SUM(units) AS units,
       SUM(sales) AS sales,
       SUM(sales) / NULLIF(SUM(units), 0) AS asp,
       COUNT(DISTINCT PRODUCT_ID) AS active_skus
FROM weekly_sku
GROUP BY WEEK_NO
ORDER BY WEEK_NO
""").df()
print(weekly_cat)

# 5. Coverage check: missing weeks
print("weeks present:", weekly_cat.WEEK_NO.nunique(), "of 102")

weekly_sku_df = con.execute("SELECT * FROM weekly_sku").df()
weekly_sku_df.to_csv("data/weekly_sku.csv", index=False)
con.execute("""
CREATE VIEW caus AS
SELECT PRODUCT_ID, STORE_ID, WEEK_NO,
       CAST(display AS VARCHAR) AS display, CAST(mailer AS VARCHAR) AS mailer
FROM read_csv_auto('data/causal_data.csv')
""")
causal = con.execute(f"""
SELECT PRODUCT_ID, WEEK_NO,
       AVG(CASE WHEN display <> '0' THEN 1.0 ELSE 0 END) AS display_share,
       AVG(CASE WHEN mailer  <> '0' THEN 1.0 ELSE 0 END) AS mailer_share
FROM caus
WHERE PRODUCT_ID IN (SELECT PRODUCT_ID FROM prod WHERE COMMODITY_DESC = '{COMMODITY}')
GROUP BY PRODUCT_ID, WEEK_NO
""").df()
causal.to_csv("data/weekly_sku_causal.csv", index=False)