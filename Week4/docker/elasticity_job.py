"""Containerised elasticity job: reads the modeling table, fits the pooled log-log model,
writes a JSON summary. Exits with a non-zero code on bad input, so an orchestrator (Airflow)
can see the task failed."""
import argparse
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import statsmodels
import statsmodels.formula.api as smf

SEASON = "sin1 + cos1 + sin2 + cos2 + trend"
REQUIRED = ["PRODUCT_ID", "WEEK_NO", "ln_units", "ln_price", "ln_price_x_promo", "promo_flag",
            "display_share", "mailer_share", "ln_sib_price", "ln_comp_price",
            "sin1", "cos1", "sin2", "cos2", "trend"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=os.getenv("INPUT_PATH", "/data/model_table_v2.csv"))
    ap.add_argument("--output", default=os.getenv("OUTPUT_PATH", "/output/elasticity_results.json"))
    args = ap.parse_args()

    if not os.path.exists(args.input):
        print(f"ERROR: input file not found: {args.input} (mount your data folder with -v)", file=sys.stderr)
        return 2
    m = pd.read_csv(args.input)
    missing = [c for c in REQUIRED if c not in m.columns]
    if missing:
        print(f"ERROR: input is missing columns: {missing}", file=sys.stderr)
        return 3
    if m[REQUIRED].isna().any().any():
        print("ERROR: input has missing values in model columns", file=sys.stderr)
        return 4

    formula = ("ln_units ~ ln_price + ln_price_x_promo + promo_flag + display_share + mailer_share"
               f" + ln_sib_price + ln_comp_price + {SEASON} + C(PRODUCT_ID)")
    res = smf.ols(formula, data=m).fit(cov_type="cluster", cov_kwds={"groups": m.PRODUCT_ID})

    lo, hi = res.conf_int().loc["ln_price"]
    promoted = res.t_test("ln_price + ln_price_x_promo = 0")
    p_lo, p_hi = np.array(promoted.conf_int()).ravel()
    out = {
        "run_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rows": int(len(m)), "skus": int(m.PRODUCT_ID.nunique()),
        "regular_elasticity": {"estimate": float(res.params["ln_price"]), "ci95": [float(lo), float(hi)]},
        "promoted_elasticity": {"estimate": float(promoted.effect[0]), "ci95": [float(p_lo), float(p_hi)]},
        "promo_interaction_p_value": float(res.pvalues["ln_price_x_promo"]),
        "r_squared": float(res.rsquared),
        "versions": {"pandas": pd.__version__, "statsmodels": statsmodels.__version__},
    }
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
