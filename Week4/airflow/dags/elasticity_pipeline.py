"""Weekly elasticity pipeline: check inputs -> fit model -> validate -> publish to the API's model folder.

Each task does one small job. The heavy work (fitting) lives in the Day 16 script, which in a
production setup would run as a container (DockerOperator / KubernetesPodOperator / Cloud Run job)
instead of a subprocess; Airflow only orchestrates: order, schedule, retries, and failure alerts.
"""
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

try:
    from airflow.sdk import dag, task            # Airflow 3.x
except ImportError:                              # Airflow 2.x
    from airflow.decorators import dag, task

PROJECT = Path(os.getenv("PROJECT_DIR", "/opt/airflow/project"))
INPUT = PROJECT / "data" / "model_table_v2.csv"
JOB = PROJECT / "Week4" / "docker" / "elasticity_job.py"
OUTPUT = PROJECT / "output" / "elasticity_results.json"
ARCHIVE = PROJECT / "output" / "archive"
PUBLISHED = PROJECT / "Week4" / "api" / "model" / "elasticity_results.json"

MIN_ROWS = 1000
MAX_DRIFT = 1.0          # refuse to publish if the elasticity moves by more than this vs the live model

default_args = {
    "owner": "adharsh",
    "retries": 2,                          # transient problems (file locks, busy machine) get another go
    "retry_delay": timedelta(seconds=30),
    "execution_timeout": timedelta(minutes=10),
}


@dag(
    dag_id="elasticity_pipeline",
    schedule="@weekly",
    start_date=datetime(2026, 12, 1),
    catchup=False,                         # do not backfill every missed week
    max_active_runs=1,                     # never two runs at once
    default_args=default_args,
    tags=["colgate-prep"],
)
def elasticity_pipeline():

    @task(retries=0)                       # a missing or tiny input is not transient: fail fast
    def check_inputs() -> dict:
        import pandas as pd
        if not INPUT.exists():
            raise FileNotFoundError(f"input not found: {INPUT}")
        df = pd.read_csv(INPUT, usecols=["PRODUCT_ID", "WEEK_NO", "ln_units", "ln_price"])
        if len(df) < MIN_ROWS:
            raise ValueError(f"only {len(df)} rows (need at least {MIN_ROWS})")
        if df.duplicated(["PRODUCT_ID", "WEEK_NO"]).any():
            raise ValueError("duplicate (SKU, week) rows in the modeling table")
        return {"rows": int(len(df)), "skus": int(df.PRODUCT_ID.nunique())}

    @task                                  # uses default_args: 2 retries, 30 s apart
    def fit_model(inputs: dict) -> str:
        cmd = [sys.executable, str(JOB), "--input", str(INPUT), "--output", str(OUTPUT)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        print(proc.stdout)
        if proc.returncode != 0:           # the job's non-zero exit code (Day 16) becomes a failed task
            raise RuntimeError(f"model job failed with exit code {proc.returncode}: {proc.stderr}")
        return str(OUTPUT)

    @task(retries=0)                       # a bad model will not fix itself on retry
    def validate_results(path: str) -> str:
        res = json.loads(Path(path).read_text())
        reg, prom = res["regular_elasticity"], res["promoted_elasticity"]
        problems = []
        if res["rows"] < MIN_ROWS:
            problems.append(f"too few rows: {res['rows']}")
        if not (-6 < reg["estimate"] < -0.5):
            problems.append(f"regular elasticity outside plausible range: {reg['estimate']:.2f}")
        if reg["ci95"][1] >= 0:
            problems.append("regular elasticity CI includes zero")
        if not (0.3 < res["r_squared"] < 1.0):
            problems.append(f"suspicious R-squared: {res['r_squared']:.2f}")
        if PUBLISHED.exists():             # drift guard against the model currently being served
            live = json.loads(PUBLISHED.read_text())["regular_elasticity"]["estimate"]
            if abs(reg["estimate"] - live) > MAX_DRIFT:
                problems.append(f"elasticity moved from {live:.2f} to {reg['estimate']:.2f}")
        if problems:
            raise ValueError("validation failed: " + "; ".join(problems))
        print(f"validation passed: regular {reg['estimate']:.3f}, promoted {prom['estimate']:.3f}")
        return path

    @task
    def publish_model(path: str) -> str:
        ARCHIVE.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        shutil.copy(path, ARCHIVE / f"elasticity_results_{stamp}.json")      # keep every version
        PUBLISHED.parent.mkdir(parents=True, exist_ok=True)
        tmp = PUBLISHED.with_suffix(".tmp")
        shutil.copy(path, tmp)
        os.replace(tmp, PUBLISHED)                                           # atomic swap: no half-written file
        print(f"published to {PUBLISHED}")
        return str(PUBLISHED)

    # Dependencies come from passing each task's output into the next one.
    publish_model(validate_results(fit_model(check_inputs())))


elasticity_pipeline()
