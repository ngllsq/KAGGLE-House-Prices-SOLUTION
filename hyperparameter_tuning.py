from omegaconf import OmegaConf
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
)
from sklearn.pipeline import Pipeline

from validation import create_regression_folds


cfg = OmegaConf.load("config.yaml")


def tune_model(X, y, preprocessor_factory, model_factory):
    model_name = cfg.model.name

    pipeline = Pipeline([
        ("preprocessor", preprocessor_factory()),
        ("model", model_factory()),
    ])

    params_grid = OmegaConf.to_container(
        cfg.model.params_grid[model_name],
        resolve=True,
    )

    param_grid = {
        f"model__{key}": value
        for key, value in params_grid.items()
    }

    folds = create_regression_folds(
        y=y,
        n_splits=cfg.k_fold.n_splits,
        shuffle=cfg.k_fold.shuffle,
        random_state=cfg.k_fold.random_state,
        n_bins=10,
    )

    search_params = {
        "estimator": pipeline,
        "cv": folds,
        "scoring": "neg_root_mean_squared_error",
        "verbose": 1,
    }

    if model_name == "dnn":
        grid_search = RandomizedSearchCV(
            param_distributions=param_grid,
            n_iter=40,
            n_jobs=1,
            random_state=42,
            **search_params,
        )

    else:
        grid_search = GridSearchCV(
            param_grid=param_grid,
            n_jobs=-1,
            **search_params,
        )

    grid_search.fit(X, y)

    print("Best parameters:", grid_search.best_params_)

    # sklearn максимизирует score, поэтому RMSE хранится со знаком минус.
    print("Best CV RMSE:", -grid_search.best_score_)

    return grid_search