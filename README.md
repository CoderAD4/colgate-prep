# Colgate-Palmolive Prep: Pricing Elasticity, MMM & Budget Optimization

Preparation project for the Global Data Science internship at Colgate-Palmolive.
Goal: build an end-to-end analytics workflow on retail data, from SQL/pandas data prep through
price elasticity and marketing mix modeling to budget optimization and deployment.

**Author:** Adharsh
**Timeline:** Nov 28, 2026 to Jan 4, 2027

## Dataset

[dunnhumby: The Complete Journey](https://www.dunnhumby.com/source-files/) (transactions, products, promotions/causal data).
One commodity (soft drinks) is analysed at SKU-week level (one `PRODUCT_ID` = one SKU).

The data is **not included** in this repo (size and license). To reproduce:
1. Download the dataset from dunnhumby (or its Kaggle mirror).
2. Place `transaction_data.csv`, `product.csv` and `causal_data.csv` in a local `data/` folder.

MMM work in Week 3 uses the simulated example data from the Google Meridian notebooks.

## Project Roadmap

| Week | Dates | Focus | Status |
|---|---|---|---|
| 1 | Nov 28 – Dec 6 | SQL, pandas, log-log elasticity, Ridge/Lasso | Complete |
| 2 | Dec 7 – 13 | Bayesian regression (Bambi), pricing and promo analytics | Complete |
| 3 | Dec 14 – 20 | Marketing mix modeling (adstock, saturation, Meridian, PyMC-Marketing) | Planned |
| 4 | Dec 21 – 27 | GCP, Docker, Cloud Run, Airflow, dbt | Planned |
| 5 | Dec 28 – Jan 3 | Budget optimization, integration, write-up | Planned |

## Repository Structure

```
colgate-prep/
├── README.md
├── .gitignore
├── data/                 # local only, not tracked
├── week1/
│   ├── Day1.py           # data loading and profiling, key integrity checks
│   ├── Day2.py           # SQL (DuckDB): joins, weekly SKU aggregation, display/mailer features
│   ├── Day3.py           # window functions, shelf price, base price, promo flag
│   ├── Day4.py           # pandas reconciliation of the SQL results
│   ├── Day5.py           # modeling table: full week grid, filters, logs, seasonality
│   ├── Day6.py           # log-log OLS (SKU fixed effects), Poisson check, per-SKU elasticities
│   ├── Day7.py           # VIF, Ridge and Lasso with time-based validation
│   ├── Day8.py           # cross-price indices, regular vs promoted elasticity, uplift
│   └── day6_diagnostics.png
├── Week2/
│   ├── Day9.py           # Bayesian elasticity model (Bambi), prior sensitivity, partial pooling by SKU
│   ├── Day10.py          # promo uplift and profitability with posterior uncertainty, COGS break-even
│   └── Day11.py          # pull-forward test, net break-even, posterior predictive check
└── ...
```

## Daily Progress Log

| Date | Day | What I did | Key takeaway |
|---|---|---|---|
| Nov 28 | 1 | Loaded dunnhumby data, profiled tables, checked key integrity | Join keys are clean; one commodity gives a manageable SKU set |
| Nov 29 | 2 | SQL joins and weekly SKU aggregation in DuckDB; added display/mailer features | Row counts after the join match the filtered source |
| Nov 30 | 3 | Window functions (LAG, RANK, rolling average), shelf price, base price, promo flag | A rolling-max base price over-flagged promos (revised later) |
| Dec 1 | 4 | Reconciled the pandas rebuild against the SQL output | Totals and window logic match |
| Dec 2 | 5 | Built the modeling table: full week grid, SKU filters, logs, seasonality, controls | Only SKUs with price and promo variation are estimable |
| Dec 3 | 6 | Log-log OLS with SKU fixed effects, Poisson check, per-SKU elasticities, diagnostics | Pooled elasticity about -2.5; heteroskedasticity handled with robust SEs |
| Dec 4 | 7 | VIF, Ridge, Lasso, time-based holdout | No collinearity problem; models beat the baseline by about 36% |
| Dec 5 | 8 | Cross-price indices, regular vs promoted elasticity, uplift | Promo weeks are slightly less price-sensitive; no cannibalization found |
| Dec 9 | 9 | Bayesian rebuild of the elasticity model in Bambi: priors, posteriors, prior sensitivity, partial pooling by SKU | Elasticity -2.40 [-2.64, -2.16], insensitive to the prior; partial pooling stabilizes noisy SKUs (e.g. +3.4 becomes -2.1) |
| Dec 10 | 10 | Promo uplift and profitability with posterior uncertainty; COGS sensitivity and break-even | Median uplift about 220% (model) vs 150% (empirical); promotions break even at unit cost of about 55% of base price |
| Dec 11 | 11 | Pull-forward test with lagged promo terms; net break-even; posterior predictive check | No net pull-forward (p = 0.53); the model fits mean, spread and max but underestimates very-low-sales weeks |

## Key Findings

| Quantity | Estimate |
|---|---|
| Pooled price elasticity (OLS) | about -2.5 (95% CI roughly -3.0 to -2.0) |
| Pooled price elasticity (Poisson) | about -2.6 |
| Regular vs promoted elasticity | -2.52 vs -2.19 (interaction +0.33, p < 0.001) |
| Own-portfolio cross-price | about 0 (no cannibalization detected) |
| Competitor cross-price | +0.38, borderline (p = 0.065; Poisson +0.09) |
| Promo share of weeks | 37% |
| Median promo uplift (empirical) | about 150% over the non-promo median |
| Holdout RMSE (OLS / Ridge / Lasso) | 0.524 / 0.516 / 0.520 vs 0.824 for a SKU-average baseline |
| Bayesian elasticity (regular / promoted) | -2.40 [-2.64, -2.16] / -2.07 [-2.33, -1.83] |
| Break-even unit cost for promotions | about 55% of base price (95% interval roughly 53 to 58%) |
| Post-promo dip (pull-forward) | none detected (combined lag effect +0.03, p = 0.53) |

Model: `ln(units) = a_SKU + b*ln(price) + c*promo + d*display + e*mailer + seasonality + trend + error`, where `b` is the price elasticity.

**Sensitivity checks**
- **Omitted-variable bias:** adding display and mailer controls moved the pooled elasticity from -3.66 to -2.54.
- **Base price definition:** a rolling-max base price flagged 79% of weeks as promo; the 80th-percentile definition gives 37%. Elasticities moved only slightly.
- **Promo flag:** nearly redundant for price estimation (-2.54 with it, -2.42 without; Lasso zeroes it). Kept for labelling promo weeks.
- **Uplift:** a model counterfactual with all promo support removed gives 408% and overstates; the empirical 150% is reported.
- **Prior sensitivity:** a weak prior N(0, 2) and a tight prior N(-2, 0.5) on the price coefficient give -2.40 and -2.39, so the data drives the result.
- **Partial pooling:** a hierarchical model pulls noisy per-SKU estimates toward the group mean (SKU 947798: OLS +3.4, Bayesian -2.1).

**Limitations**
- The competitor index averages 1,696 SKUs across 37 manufacturers, which dilutes cross-price effects.
- Display and mailer coverage in the source data is incomplete (missing records treated as zero).
- Promo weeks are inferred from price (10% below base), not from a promotion calendar.
- Promo profitability depends on an assumed unit cost, which the dataset does not contain; the break-even cost ratio is reported instead of a single profit figure.
- Bayesian intervals assume independent errors and are narrower than the clustered OLS intervals; the clustered OLS and Poisson intervals are treated as primary.
- The normal likelihood on log units underestimates very-low-sales weeks (posterior predictive check on minimum and skewness); a negative binomial model would address this.

## How to Run

```bash
git clone https://github.com/CoderAD4/colgate-prep.git
cd colgate-prep
pip install pandas numpy scikit-learn statsmodels duckdb matplotlib
# place the dataset in ./data/, then run in order:
python week1/Day1.py
python week1/Day2.py
python week1/Day3.py
python week1/Day4.py
python week1/Day5.py
python week1/Day6.py
python week1/Day7.py
python week1/Day8.py
# Week 2 needs extra packages (nutpie avoids needing a C++ compiler on Windows):
pip install bambi nutpie arviz "numpy<2.3"
python Week2/Day9.py
python Week2/Day10.py
python Week2/Day11.py
```

## Tools

Python (pandas, statsmodels, scikit-learn), SQL (DuckDB/SQLite), Bambi/PyMC, Google Meridian, PyMC-Marketing,
SciPy (differential evolution), Docker, Cloud Run, Airflow, dbt.