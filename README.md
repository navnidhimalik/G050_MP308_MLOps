# SCSE3040 MLOps Mini Project — Group G050 (MP308)

**Problem ID:** `MP308` — Warehouse Picking Time (Dehradun Fulfilment Centre)  
**Group ID:** `G050`  
**Batch:** 73  
**Faculty:** Dr. Avantika Saklani  

## Group Members

| Enrolment No. | Name |
|---|---|
| `S24CSEU2807` | Md AmaanHaque |
| `S24CSEU0368` | NAVNIDHIMALIK |
| `S24CSEU2818` | ShikharVerma |
| `S24CSEU2805` | RiditSaxena |

## Project Goal

Predict `pick_seconds` (time in seconds to pick a warehouse order at the Dehradun Fulfilment Centre) as a regression task evaluated with **MAE** (Mean Absolute Error), wrapped in an end-to-end MLOps pipeline.

## Repository Layout (Stage 1 Ready)

```text
├── README.md
├── GROUP.md
├── PROBLEM.md
├── STUDENT_HANDBOOK.md
├── requirements.txt
├── params.yaml
├── .dvc/
├── data/
│   └── raw/
│       ├── train.csv.dvc          # DVC-tracked (raw CSV is not committed)
│       ├── later.csv.dvc          # DVC-tracked (raw CSV is not committed)
│       └── holdout_features.csv   # Holdout features (no target)
├── reports/
│   └── findings.yaml              # Data issues section filled for Stage 1
└── src/
    └── mp308/
        ├── __init__.py
        ├── config.py              # Loads params.yaml & computes file SHA-256
        └── data_audit.py          # Detects all 7 data issues in train.csv
```

## Stage 1 Status

- [x] Public repository initialized with DVC tracking for `data/raw/train.csv` and `data/raw/later.csv`
- [x] `src/mp308/config.py` and `src/mp308/data_audit.py` implemented to programmatically audit all 7 data problem categories
- [x] `reports/findings.yaml` (`data_issues` section) populated from code output

### Quick Verification

```bash
pip install -r requirements.txt
python -m src.mp308.data_audit
```

## Contributing (For Group Members)

1. Clone this repository and create a branch for your work:
   ```bash
   git clone <repo-url>
   cd G050_MP308_MLOps
   git checkout -b <your-feature-branch>
   ```
2. Make sure your local `git config user.name` and `git config user.email` match **your own GitHub account** before committing.
3. Do **not** open `train.csv` in Excel or modify raw CSV files; obtain raw files from the group archive or DVC cache.
4. Next stages to complete together:
   - **Stage 2:** Cleaning pipeline in `src/mp308/`, MLflow tracking (`sqlite:///mlflow.db`) & model registry (`@champion`), `pytest` tests (`tests/test_*.py`).
   - **Stage 3:** FastAPI service (`app/main.py`), `Dockerfile`, `.dockerignore`, GitHub Actions CI (`.github/workflows/ci.yml`), Kubernetes manifests (`k8s/`), JSON stdout logging.
   - **Stage 4:** Drift monitoring (PSI & per-shift MAE), v2 retraining & promotion check, `predictions/holdout_predictions.csv`, final `reports/findings.yaml`.
