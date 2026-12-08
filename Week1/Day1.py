import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
print(os.getcwd())
import pandas as pd
tx   = pd.read_csv("data/transaction_data.csv")
prod = pd.read_csv("data/product.csv")
caus = pd.read_csv("data/causal_data.csv")
for name, df in [("tx", tx), ("prod", prod), ("caus", caus)]:
    print(f"\n=== {name} === shape={df.shape}")
    print(df.dtypes)
    print("nulls:\n", df.isna().sum()[lambda s: s > 0])
    print("full-row duplicates:", df.duplicated().sum())
print("tx products missing from product table:",
      (~tx.PRODUCT_ID.isin(prod.PRODUCT_ID)).sum())
print("product_id duplicates in product table:",
      prod.PRODUCT_ID.duplicated().sum())
print("qty<=0:", (tx.QUANTITY <= 0).sum(), "| sales<0:", (tx.SALES_VALUE < 0).sum())
print("weeks:", tx.WEEK_NO.min(), "to", tx.WEEK_NO.max())