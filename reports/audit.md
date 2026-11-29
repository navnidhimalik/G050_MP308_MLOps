# G050 Stage 4 verification

The Stage 4 code, MLflow database, exported model, and results were transferred from the [group's original implementation](https://github.com/Ridit-007/G050_MP308-Warehouse-Picking-MLOps/commit/3a0850098a4734bc2ce5f97eb7c6a90d359755ad). The two repositories have matching training and monitoring settings and DVC fingerprints for the labeled data.

| Check in this repository | Result |
|---|---|
| Automated tests | All 12 passed locally using the pinned environment. |
| MLflow registry | SQLite integrity passed. The champion alias points to version 2. |
| Holdout output | The prediction command reproduced the committed CSV. All 250 IDs matched the holdout input in order. |

The transferred run recorded a check-set MAE of 38.25 seconds for v1 and 22.21 seconds for v2. This 41.9% reduction met the 10% promotion threshold. The original training runs are preserved in the database. [Full findings](findings.yaml)
