"""Predict every holdout order with the exported champion pipeline."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from warehouse_mlops.preprocessing import clean_dataframe, get_feature_columns, load_params


def predict_holdout(params_path: str | Path = "params.yaml") -> Path:
    params = load_params(params_path)
    data = params["data"]
    holdout = pd.read_csv(Path(data["raw_dir"]) / data["holdout_file"], dtype={"record_id": str})
    if holdout["record_id"].isna().any() or not holdout["record_id"].is_unique:
        raise ValueError("Holdout record IDs must be present and unique")

    features = clean_dataframe(holdout, params, is_training=False)[get_feature_columns(params)]
    champion = joblib.load(params["output"]["model_path"])
    predictions = champion.predict(features)
    if not np.isfinite(predictions).all():
        raise ValueError("The champion returned a non-finite holdout prediction")
    output = Path(params["output"]["predictions_path"])
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"record_id": holdout["record_id"], "prediction": predictions}).to_csv(
        output, index=False
    )
    return output


if __name__ == "__main__":
    print(predict_holdout())
