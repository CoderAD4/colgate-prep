# Colgate-Palmolive Prep: Pricing Elasticity, MMM & Budget Optimization

Preparation project for the Global Data Science internship at Colgate-Palmolive.
Goal: build an end-to-end analytics workflow on retail data, from SQL/pandas data prep through
price elasticity and marketing mix modeling to budget optimization and deployment.

**Author:** Adharsh
**Timeline:** Nov 28, 2026 to Jan 4, 2027

## Dataset

[dunnhumby: The Complete Journey](https://www.dunnhumby.com/source-files/) (transactions, products, promotions/causal data).

The data is **not included** in this repo (size and license). To reproduce:
1. Download the dataset from dunnhumby (or its Kaggle mirror).
2. Place `transaction_data.csv`, `product.csv` and `causal_data.csv` in a local `data/` folder.

MMM work in Week 3 uses the simulated example data from the Google Meridian notebooks.

## Project Roadmap

| Week | Dates | Focus | Status |
|---|---|---|---|
| 1 | Nov 28 – Dec 6 | SQL, pandas, log-log elasticity, Ridge/Lasso | In progress |
| 2 | Dec 7 – 13 | Bayesian regression (Bambi), pricing and promo analytics | Planned |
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
│   ├── Day1.py           # data loading and profiling
│   └── ...
├── week2/
└── ...
```

## Daily Progress Log

| Date | Day | What I did | Key takeaway |
|---|---|---|---|
| Nov 28 | 1 | Loaded dunnhumby data, profiled tables, checked key integrity | |
| Nov 29 | 2 | | |
| Nov 30 | 3 | | |
| Dec 1 | 4 | | |
| Dec 2 | 5 | | |
| Dec 3 | 6 | | |
| Dec 4 | 7 | | |
| Dec 5 | 8 | | |
| Dec 6 | 9 | | |

## Key Findings

_Fill in as the project progresses: elasticity estimates, model comparisons, MMM ROI results, optimization output._

## How to Run

```bash
git clone https://github.com/<your-username>/colgate-prep.git
cd colgate-prep
pip install pandas numpy scikit-learn statsmodels duckdb
# place the dataset in ./data/, then:
python week1/Day1.py
```

## Tools

Python (pandas, statsmodels, scikit-learn), SQL (DuckDB/SQLite), Bambi/PyMC, Google Meridian, PyMC-Marketing,
SciPy (differential evolution), Docker, Cloud Run, Airflow, dbt.
