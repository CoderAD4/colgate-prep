# Running this project on Google Cloud: architecture note

Written from the Day 16 to 19 components (Docker job, API, Airflow DAG, dbt) and Google's current documentation.
Nothing here was deployed except the local Docker containers; the mapping is a design, not a measured setup.
Product names on Google Cloud change fairly often, so check the names against the console before quoting them.

## Flow

```
raw data ──► BigQuery / Cloud Storage ──► dbt (SQL transforms + tests)
                                              │
Cloud Composer (managed Airflow)  ── schedules and orders everything below ──►
   1. dbt build                 → clean, tested tables
   2. fit model                 → container (Cloud Run job), image from Artifact Registry
   3. validate (drift guard)    → fail the run, alert, do not publish
   4. publish results           → versioned file in Cloud Storage (or Vertex AI Model Registry)
                                              │
                         Cloud Run service (the what-if API) reads the published results
```

## Project component to GCP service

| Project piece | What it does now | On GCP |
|---|---|---|
| `data/*.csv` | Local files | Cloud Storage bucket (raw landing zone) and BigQuery tables |
| dbt project (DuckDB) | SQL transforms and 15 tests | Same dbt project with the BigQuery adapter. SQL dialects differ (my window-quantile base price may need rewriting) |
| `elasticity_job.py` + Dockerfile | Fits the model, writes JSON, exit code 0 or non-zero | Image in Artifact Registry, run as a **Cloud Run job** (batch: runs to completion). Vertex AI custom training if it ever needs GPUs or large machines |
| Airflow DAG | Order, schedule, retries, validation, publish | **Cloud Composer** (managed Airflow). Same DAG; tasks would use Google operators (run a Cloud Run job, run dbt, check a bucket) instead of subprocess |
| FastAPI app | What-if endpoint | **Cloud Run service** (scales to zero). Vertex AI endpoints if many models need shared serving and monitoring |
| `elasticity_results.json` | File copied into `api/model/` | Object in a versioned Cloud Storage bucket; Vertex AI Model Registry if models need lineage, aliases and approvals |
| `git push` | Manual | **Cloud Build** trigger: run tests, build image, push to Artifact Registry, deploy |

## Projects, access and storage

- **Project:** the container for resources, billing and enabled APIs. Use separate projects for dev and prod.
- **IAM:** who (principal: user, group, service account) can do what (role) on which resource. Each component gets its own **service account** with the least privilege it needs, e.g. the model job can read the raw bucket and write the results bucket, nothing else. Humans get roles on groups, not individual permissions.
- **Secrets:** Secret Manager, never in the repo or the image (`.env` and keys are in `.gitignore`).
- **Storage:** Cloud Storage for files and artifacts (object versioning on), BigQuery for analytical tables.
- **Compute choices:** Cloud Run (stateless containers, scale to zero), GKE (managed Kubernetes), Compute Engine (VMs), Vertex AI (managed ML training and serving).

## Cloud Run vs GKE

| | Cloud Run | GKE |
|---|---|---|
| You manage | The container only | Cluster, node pools, networking, upgrades (less so in Autopilot) |
| Fits | Stateless APIs and batch jobs like these | Many interdependent services, custom networking, GPUs, long-running stateful workloads |
| Cost shape | Pay for request or run time, scales to zero | Pay for the cluster capacity |

For this project Cloud Run is enough. GKE would add operations work with no benefit.

## MLOps for this model

- **Deployment:** image built by Cloud Build, tagged by version, rollback by redeploying an earlier revision.
- **Reproducibility:** pinned dependencies, immutable image digests, data versioning (bucket versioning, BigQuery time travel), code and config in git, every published model archived with a timestamp (the DAG already does this).
- **Monitoring, at three levels:**
  - System: request errors and latency (Cloud Logging and Monitoring alerts, the `/health` endpoint).
  - Data: freshness, volume, duplicates, ranges (dbt tests and the DAG's `check_inputs`).
  - Model: drift and plausibility (the DAG's drift guard, checks on elasticity range and R-squared). Vertex AI Model Monitoring covers feature and prediction drift for models served on Vertex AI.
- **Retraining:** a schedule (weekly DAG) or a trigger on new data; never publish automatically without the validation step.
- **MMM-specific:** re-estimate on new data, check calibration against fresh experiments, and compare new vs live ROI before swapping.

## Cost and safety habits

Budgets and alerts on the billing account, scale-to-zero services, delete demo resources, no `--allow-unauthenticated` outside demos, least-privilege service accounts, and no credentials in git.
