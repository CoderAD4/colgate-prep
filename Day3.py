import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))

import duckdb

con = duckdb.connect()
con.execute("CREATE VIEW w AS SELECT * FROM read_csv_auto('data/weekly_sku.csv')")

# 0. Sign check: in dunnhumby, discounts are stored as NEGATIVE numbers
print(con.execute("""
SELECT MIN(retail_disc) AS min_retail, MAX(retail_disc) AS max_retail,
       MIN(coupon_match_disc) AS min_coupon, MAX(coupon_match_disc) AS max_coupon
FROM w
""").df())

# 1. LAG: week-over-week change in ASP and units per SKU
print(con.execute("""
SELECT PRODUCT_ID, WEEK_NO, asp,
       LAG(asp)   OVER (PARTITION BY PRODUCT_ID ORDER BY WEEK_NO) AS prev_asp,
       asp / LAG(asp) OVER (PARTITION BY PRODUCT_ID ORDER BY WEEK_NO) - 1 AS asp_wow,
       units,
       units - LAG(units) OVER (PARTITION BY PRODUCT_ID ORDER BY WEEK_NO) AS units_wow
FROM w
ORDER BY PRODUCT_ID, WEEK_NO
LIMIT 10
""").df())

# 2. RANK: SKU ranking by sales within each week, plus total-sales rank overall
print(con.execute("""
SELECT WEEK_NO, PRODUCT_ID, sales,
       RANK() OVER (PARTITION BY WEEK_NO ORDER BY sales DESC) AS rank_in_week
FROM w
QUALIFY rank_in_week <= 3
ORDER BY WEEK_NO, rank_in_week
LIMIT 15
""").df())

# 3. Rolling 4-week average units (RANGE uses week numbers, so gaps don't distort it)
print(con.execute("""
SELECT PRODUCT_ID, WEEK_NO, units,
       AVG(units) OVER (PARTITION BY PRODUCT_ID ORDER BY WEEK_NO
                        RANGE BETWEEN 3 PRECEDING AND CURRENT ROW) AS units_4wk_avg
FROM w
ORDER BY PRODUCT_ID, WEEK_NO
LIMIT 10
""").df())

# 4. CTE: shelf price, base price, discount depth, promo flag
base = con.execute("""
WITH shelf AS (
    SELECT PRODUCT_ID, WEEK_NO, units, sales, asp,
           (sales - retail_disc - coupon_match_disc) / NULLIF(units, 0) AS shelf_price
    FROM w
    WHERE units > 0
),
based AS (
    SELECT *,
           MAX(shelf_price) OVER (PARTITION BY PRODUCT_ID ORDER BY WEEK_NO
                                  RANGE BETWEEN 6 PRECEDING AND 6 FOLLOWING) AS base_price
    FROM shelf
)
SELECT *,
       1 - asp / base_price AS discount_pct,
       CASE WHEN 1 - asp / base_price >= 0.05 THEN 1 ELSE 0 END AS promo_flag
FROM based
""").df()

print(base.describe())
print("promo weeks share:", base.promo_flag.mean())
print("asp > base_price rows:", (base.asp > base.base_price * 1.001).sum())

base.to_csv("data/weekly_sku_base.csv", index=False)