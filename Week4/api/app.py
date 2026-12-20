"""Small serving API for the elasticity model.

Training and serving are separate: the Day 16 job fits the model and writes elasticity_results.json;
this app only loads that file (no data, no model fitting) and answers questions with it.
"""
import json
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

RESULTS_PATH = Path(os.getenv("RESULTS_PATH", Path(__file__).parent / "model" / "elasticity_results.json"))
VALID_RANGE_PCT = 30      # estimates are only trustworthy for price moves within roughly this range

app = FastAPI(title="Price elasticity API", version="0.1")


def load_results() -> dict:
    if not RESULTS_PATH.exists():
        raise RuntimeError(f"results file not found: {RESULTS_PATH}")
    return json.loads(RESULTS_PATH.read_text())


RESULTS = load_results()          # loaded once at startup, not on every request


class WhatIf(BaseModel):
    price_change_pct: float = Field(..., ge=-50, le=100, description="Price change in percent, e.g. -10 for a 10% cut")
    promoted: bool = Field(False, description="Use the promoted-week elasticity instead of the regular one")
    baseline_units: float | None = Field(None, gt=0, description="Optional current weekly units, to get predicted units")


def volume_change(elasticity: float, d: float) -> float:
    """Log-log model: Q1/Q0 = (P1/P0) ** elasticity, so the volume change is (1 + d) ** e - 1."""
    return (1 + d) ** elasticity - 1


@app.get("/health")
def health():
    return {"status": "ok", "model_run_at_utc": RESULTS["run_at_utc"]}


@app.get("/elasticity")
def elasticity():
    return {k: RESULTS[k] for k in ("regular_elasticity", "promoted_elasticity", "promo_interaction_p_value",
                                    "rows", "skus", "run_at_utc")}


@app.post("/whatif")
def whatif(req: WhatIf):
    key = "promoted_elasticity" if req.promoted else "regular_elasticity"
    e = RESULTS[key]["estimate"]
    lo_e, hi_e = RESULTS[key]["ci95"]
    d = req.price_change_pct / 100
    if d <= -1:
        raise HTTPException(status_code=422, detail="price change must be above -100%")

    vol = volume_change(e, d)
    vol_bounds = sorted([volume_change(lo_e, d), volume_change(hi_e, d)])      # CI from the elasticity CI
    rev = (1 + d) * (1 + vol) - 1
    rev_bounds = sorted([(1 + d) * (1 + b) - 1 for b in vol_bounds])

    out = {
        "elasticity_used": e,
        "volume_change_pct": round(vol * 100, 2),
        "volume_change_pct_ci95": [round(b * 100, 2) for b in vol_bounds],
        "revenue_change_pct": round(rev * 100, 2),
        "revenue_change_pct_ci95": [round(b * 100, 2) for b in rev_bounds],
        "note": "Revenue only: the model has no unit costs, so this says nothing about profit.",
    }
    if abs(req.price_change_pct) > VALID_RANGE_PCT:
        out["warning"] = f"Price change is outside +/-{VALID_RANGE_PCT}%, beyond most of the observed data; treat as an extrapolation."
    if req.baseline_units is not None:
        out["predicted_units"] = round(req.baseline_units * (1 + vol), 1)
    return out
