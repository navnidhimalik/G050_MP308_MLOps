# Warehouse Picking Time Prediction

SCSE3040 MLOps mini project · Group **G050** · Problem **MP308** · Batch **73**

Faculty mentor Dr. Avantika Saklani

This project predicts how many seconds a warehouse order will take to pick at the Dehradun Fulfilment Centre. The estimate helps staff identify longer orders early. The regression target is `pick_seconds`, and the primary metric is mean absolute error (MAE) in seconds. [Problem specification](PROBLEM.md)

| Enrolment No. | Team member |
|---|---|
| S24CSEU2805 | Ridit Saxena |
| S24CSEU2818 | Shikhar Verma |
| S24CSEU2807 | Md Amaan Haque |
| S24CSEU0368 | Navnidhi Malik |

## Local setup

From the repository root, create a virtual environment with Python 3.12 or newer and install the pinned dependencies.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -e .
```

On macOS or Linux, activate the environment with `source .venv/bin/activate`.

The committed model can serve predictions immediately after setup. To audit or retrain, copy the original `train.csv` and `later.csv` from the group archive into `data/raw/`. Keep those files out of Git and preserve their contents so their hashes match the DVC pointers. This repository has no shared DVC remote, so use the group archive to restore those two files.

## Stage 1 — Data versioning and audit

| File | Rows | Use |
|---|---:|---|
| `train.csv` | 1,031 | January–June data used to train the baseline. Deduplication leaves 1,000 rows. |
| `later.csv` | 300 | July–August data used for drift monitoring, retraining, and the chronological check set. |
| `holdout_features.csv` | 250 | September features used to generate the final predictions. |

DVC records the fingerprints of the two labeled datasets. The holdout features are committed. Run the audit to print the training SHA-256 and the seven data-quality checks.

```text
python -m warehouse_mlops.data_quality
```

| Check | Finding |
|---|---|
| Leakage | `pick_time_from_scanner` is available after picking and is excluded from model inputs. |
| Unit mix-up | The audit found no unit conversion issue. |
| Sentinel values | `shift_hour = -1` appears in 55 rows. |
| Duplicate records | The audit found 31 extra copies. |
| Stuck sensor | `shelf_height_m` was stuck at 1.35 m from 9 to 24 May 2026. |
| Target typos | The audit found no cluster of targets with an extra zero. |
| Spelling variants | `zone_type` has three real categories after normalizing spelling and spacing. |

[Original Stage 1 audit](src/mp308/data_audit.py) · [Audit code](src/warehouse_mlops/data_quality.py) · [Training DVC pointer](data/raw/train.csv.dvc) · [Later DVC pointer](data/raw/later.csv.dvc) · [Full findings](reports/findings.yaml)

## Stage 2 — Cleaning, training, and model tracking

The cleaning code removes duplicate training rows and the scanner leakage column, normalizes categories, and treats sentinel and stuck-sensor values as missing. The scikit-learn pipeline imputes numeric features with the median, scales them, and one-hot encodes the categorical features. The model uses six numeric features plus `zone_type` and `shift`.

Four candidates were scored using five-fold cross-validation on the cleaned training set.

| Candidate | Mean CV MAE (seconds) |
|---|---:|
| **Ridge (v1)** | **13.89** |
| Gradient Boosting | 16.93 |
| Histogram Gradient Boosting | 17.21 |
| Random Forest | 20.54 |

MLflow saves the original training file’s SHA-256, model parameters, and MAE for each run. Ridge was registered as version 1 of `warehouse_picking_model`. The committed SQLite database contains four baseline runs and one retraining run. [Configuration](params.yaml) · [Preprocessing](src/warehouse_mlops/preprocessing.py) · [Training code](src/warehouse_mlops/train.py) · [MLflow database](mlflow.db)

## Stage 3 — API, tests, and deployment

Start the FastAPI service or run the container from the repository root.

```text
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000

docker build -t mp308-api:1.0 .
docker run --rm -p 127.0.0.1:8000:8000 mp308-api:1.0
```

Open the interactive API docs at [localhost:8000/docs](http://localhost:8000/docs). `GET /health` returns `"status": "ok"`. `POST /predict` returns the estimated picking time in seconds and the model filename. An example request body is below.

```json
{
  "items_in_order": 18,
  "aisle_distance_m": 210.5,
  "picker_exp_months": 24,
  "shelf_height_m": 1.4,
  "shift_hour": 10,
  "order_weight_kg": 12.5,
  "zone_type": "ambient",
  "shift": "Morning"
}
```

The API rejects unknown fields, weights above 45 kg, and negative picker experience with HTTP 422. It writes one structured JSON line to stdout for each successful prediction.

The Kubernetes deployment runs four replicas of `mp308-api:1.0`. Service `mp308-svc` forwards port 80 to container port 8000. Readiness and liveness both probe `/health`, with a longer initial delay for liveness. Make the image available to your cluster's nodes before applying the manifests.

```text
kubectl apply -f k8s/
kubectl rollout status deployment/mp308-api
kubectl port-forward service/mp308-svc 8000:80
```

Run the 12 tests locally with `python -m pytest -v`. GitHub Actions runs the suite on Python 3.12 for pushes and pull requests. [API code](app/main.py) · [Dockerfile](Dockerfile) · [Kubernetes manifests](k8s/) · [Tests](tests/) · [CI workflow](.github/workflows/ci.yml)

## Stage 4 — Drift, retraining, and final predictions

Population Stability Index (PSI) compares each numeric feature in the cleaned training data with the July–August data. The code uses training deciles as shared bin boundaries, merges ties, counts values outside the training range, and excludes missing observations feature by feature.

| Numeric feature | PSI |
|---|---:|
| `items_in_order` | 0.0740 |
| `aisle_distance_m` | 0.0468 |
| `picker_exp_months` | 0.0515 |
| `shelf_height_m` | 0.0508 |
| `shift_hour` | 0.0970 |
| **`order_weight_kg`** | **5.6087** |

| Shift | v1 MAE on all later orders (seconds) |
|---|---:|
| **Morning** | **123.80** |
| Evening | 25.82 |
| Night | 24.65 |

Gradient Boosting v2 trained on the 1,000 cleaned training rows plus the first 210 later orders by date. Both models were evaluated on the last 90 later orders. Orders with the same date retain their original CSV order.

| Model | Check-set MAE (seconds) |
|---|---:|
| Ridge v1 | 38.25 |
| **Gradient Boosting v2** | **22.21** |

The **41.9%** reduction exceeded the **10%** promotion threshold. MLflow points `warehouse_picking_model@champion` to version 2, and `models/model.joblib` is the exported champion used by the API and holdout script. The holdout CSV has one row per record and exactly the columns `record_id,prediction`. [Monitoring code](src/warehouse_mlops/monitoring.py) · [Prediction code](src/warehouse_mlops/predict.py) · [Full findings](reports/findings.yaml) · [250 holdout predictions](predictions/holdout_predictions.csv)

### Reproduce the training and holdout results

In a fresh clone with the original labeled CSVs restored, move the committed `mlflow.db` aside as a backup. Run the following commands in order to create a fresh registry with versions 1 and 2.

```text
python -m warehouse_mlops.train
python -m warehouse_mlops.monitoring
python -m warehouse_mlops.predict
```

MLflow rebuilds the model artifacts locally under `mlruns/`. To regenerate only the holdout CSV, run `python -m warehouse_mlops.predict` with the committed champion and holdout features.

[Stage 4 verification report](reports/audit.md)
