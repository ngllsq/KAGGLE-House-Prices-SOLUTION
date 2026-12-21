import numpy as np
import joblib
import pandas as pd

from pathlib import Path


def predict(test_df, models_dir="models"):
    models_dir = Path(models_dir)

    preprocessor = joblib.load(
        models_dir / "preprocessor.pkl"
    )

    model = joblib.load(
        models_dir / "model.pkl"
    )

    X_test = preprocessor.transform(test_df)

    return model.predict(X_test)


def inverse_transform_target(predictions, transform_name):
    predictions = np.asarray(predictions)

    if transform_name == "log1p":
        return np.maximum(np.expm1(predictions), 0)

    if transform_name in (None, "none"):
        return np.maximum(predictions, 0)

    raise ValueError(
        "target_transform must be 'log1p' or 'none'."
    )


def create_submission(
    test_df,
    predictions,
    target_transform="log1p",
    output_path="submission.csv",
):
    predictions = inverse_transform_target(
        predictions,
        target_transform,
    )

    submission = pd.DataFrame({
        "Id": test_df["Id"],
        "SalePrice": predictions,
    })

    submission.to_csv(output_path, index=False)

    return submission