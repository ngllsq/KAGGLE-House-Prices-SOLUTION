import json
from datetime import datetime
from pathlib import Path

import pandas as pd


def save_experiment(
    model_name,
    model_params,
    preprocessor_params,
    cv_results,
    output_path="experiments.csv",
):
    experiment = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "model": model_name,
        "model_params": json.dumps(model_params),
        "preprocessor_params": json.dumps(
            preprocessor_params
        ),
        "mean_rmse": cv_results["RMSE"].mean(),
        "std_rmse": cv_results["RMSE"].std(),
    }

    for _, row in cv_results.iterrows():
        fold = int(row["Fold"])

        experiment[f"fold_{fold}_rmse"] = row["RMSE"]

    results = pd.DataFrame([experiment])

    file_exists = Path(output_path).exists()

    results.to_csv(
        output_path,
        mode="a",
        header=not file_exists,
        index=False,
    )