"""Compare later orders with training data and select the registered champion."""

from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
from mlflow.tracking import MlflowClient
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline

from warehouse_mlops.data_quality import file_sha256
from warehouse_mlops.preprocessing import (
    build_preprocessor,
    clean_dataframe,
    get_feature_columns,
    load_params,
)
from warehouse_mlops.train import build_estimator


def population_stability_index(
    reference: pd.Series, later: pd.Series, bins: int
) -> float:
    """Compare the distributions using quantiles of the cleaned reference data."""
    reference = reference.dropna().to_numpy(dtype=float)
    later = later.dropna().to_numpy(dtype=float)
    if not reference.size or not later.size:
        raise ValueError("PSI requires observations in both periods")

    # Tied quantiles share a boundary. Open tails count values outside train's range.
    quantiles = np.quantile(reference, np.linspace(0, 1, bins + 1))
    boundaries = np.unique(quantiles[1:-1])
    if boundaries.size and boundaries[0] == quantiles[0]:
        # Give a mass of tied minimum values its own bin.
        boundaries[0] = np.nextafter(boundaries[0], np.inf)
    edges = np.r_[-np.inf, np.unique(boundaries), np.inf]
    if quantiles[0] == quantiles[-1]:
        value = quantiles[0]
        edges = [-np.inf, value, np.nextafter(value, np.inf), np.inf]

    reference_share = np.histogram(reference, bins=edges)[0] / reference.size
    later_share = np.histogram(later, bins=edges)[0] / later.size
    reference_share = np.maximum(reference_share, 1e-6)
    later_share = np.maximum(later_share, 1e-6)
    return float(np.sum((later_share - reference_share) * np.log(later_share / reference_share)))


def monitor_and_retrain(params_path: str | Path = "params.yaml") -> dict:
    params = load_params(params_path)
    data = params["data"]
    raw_dir = Path(data["raw_dir"])
    train_path = raw_dir / data["train_file"]
    later_path = raw_dir / data["later_file"]
    train_hash = file_sha256(train_path)
    later_hash = file_sha256(later_path)
    train = clean_dataframe(pd.read_csv(train_path), params)
    later = clean_dataframe(pd.read_csv(later_path), params, is_training=False)
    dates = pd.to_datetime(later["date"], format="%Y-%m-%d", errors="raise")
    if dates.isna().any():
        raise ValueError("Every later order must have a date")
    later = later.loc[dates.sort_values(kind="stable").index]
    settings = params["monitoring"]
    split = int(len(later) * settings["later_split_ratio"])
    if not 0 < split < len(later):
        raise ValueError("The chronological split must have rows in both parts")
    fit, check = later.iloc[:split], later.iloc[split:]
    features = get_feature_columns(params)
    target = params["features"]["target"]
    psi = {
        column: population_stability_index(train[column], later[column], settings["psi_bins"])
        for column in params["features"]["numeric"]
    }

    tracking = params["mlflow"]
    mlflow.set_tracking_uri(tracking["tracking_uri"])
    mlflow.set_experiment(tracking["experiment_name"])
    client = MlflowClient()
    name = tracking["registered_model_name"]
    v1_version = client.get_model_version(name, "1")
    if client.get_run(v1_version.run_id).data.params.get("data_sha256") != train_hash:
        raise ValueError("The original training file does not match registered v1")
    v1 = mlflow.sklearn.load_model(f"models:/{name}/1")

    actual = later[target].to_numpy()
    v1_predictions = v1.predict(later[features])
    errors_by_shift = pd.Series(np.abs(actual - v1_predictions)).groupby(
        later["shift"].to_numpy()
    ).mean()
    mae_by_group = {shift: float(mae) for shift, mae in errors_by_shift.items()}
    v1_mae = float(mean_absolute_error(check[target], v1_predictions[split:]))

    candidate = params["training"]["retrain"]
    run_params = {
        "model_stage": "v2",
        "model_type": candidate["name"],
        "data_sha256": train_hash,
        "later_sha256": later_hash,
        "v1_run_id": v1_version.run_id,
        "train_rows_cleaned": len(train) + len(fit),
        "later_fit_rows": len(fit),
        "later_check_rows": len(check),
        **candidate["params"],
    }
    versions = {
        int(version.version): version
        for version in client.search_model_versions(f"name='{name}'")
    }
    v2_version = versions.get(2)
    if v2_version is None:
        combined = pd.concat([train, fit], ignore_index=True)
        v2 = Pipeline(
            [
                ("preprocessor", build_preprocessor(params)),
                ("model", build_estimator(candidate["name"], candidate["params"])),
            ]
        )
        v2.fit(combined[features], combined[target])
        with mlflow.start_run(run_name="v2_retrain"):
            mlflow.log_params(run_params)
            model = mlflow.sklearn.log_model(
                sk_model=v2, name="model", serialization_format="cloudpickle"
            )
            v2_version = mlflow.register_model(model.model_uri, name)
    else:
        previous = client.get_run(v2_version.run_id).data.params
        if any(previous.get(key) != str(value) for key, value in run_params.items()):
            raise ValueError("Registered v2 used different inputs. Rebuild the registry from v1.")
        v2 = mlflow.sklearn.load_model(f"models:/{name}/2")

    v2_mae = float(mean_absolute_error(check[target], v2.predict(check[features])))
    max_v2_mae = v1_mae * settings["promotion_max_ratio"]
    promote = v1_mae > 0 and v2_mae <= max_v2_mae
    champion = v2_version if promote else v1_version
    metrics = {
        "mae_later_v1": float(mean_absolute_error(actual, v1_predictions)),
        "mae_check_v1": v1_mae,
        "mae_check": v2_mae,
        "promotion_threshold": max_v2_mae,
        "promoted": float(promote),
    }
    logged_metrics = client.get_run(v2_version.run_id).data.metrics
    if any(logged_metrics.get(key) != value for key, value in metrics.items()):
        mlflow.log_metrics(metrics, run_id=v2_version.run_id)
    client.set_registered_model_alias(name, tracking["champion_alias"], champion.version)
    model_path = Path(params["output"]["model_path"])
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(v2 if promote else v1, model_path, compress=3)

    results = {
        "psi": psi,
        "most_drifted_feature": max(psi, key=psi.get),
        "mae_by_group": mae_by_group,
        "worst_served_group": max(mae_by_group, key=mae_by_group.get),
        "mae_v1_on_check": v1_mae,
        "mae_v2_on_check": v2_mae,
        "decision": "promote" if promote else "keep",
    }
    findings_path = Path(params["output"]["findings_path"])
    findings = yaml.safe_load(findings_path.read_text(encoding="utf-8"))
    findings["tracking"] = {
        "experiment_name": tracking["experiment_name"],
        "best_run_id": v1_version.run_id,
        "registered_model_name": name,
        "champion_version": int(champion.version),
    }
    findings["monitoring"] = results
    findings_path.write_text(yaml.safe_dump(findings, sort_keys=False), encoding="utf-8")
    return results


if __name__ == "__main__":
    print(yaml.safe_dump(monitor_and_retrain(), sort_keys=False), end="")
