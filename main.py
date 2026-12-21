import numpy as np
from pathlib import Path

from omegaconf import OmegaConf

from data import Dataset
from ensembles import Ensemble
from experiment_tracking import save_experiment
from hyperparameter_tuning import tune_model
from inference import create_submission, predict
from model_training import train_final_model
from models import get_model_factory
from preprocessing import DataPreprocessor, remove_outliers
from validation import cross_validate_model


cfg = OmegaConf.load("config.yaml")


def transform_target(y, transform_name):
    if transform_name == "log1p":
        return np.log1p(y)

    if transform_name in (None, "none"):
        return y.copy()

    raise ValueError(
        "target_transform must be 'log1p' or 'none'."
    )


def main():
    train_df = Dataset.load(cfg.paths.train_path)
    test_df = Dataset.load(cfg.paths.test_path)

    train_df = Dataset.reduce_mem_usage(train_df)
    test_df = Dataset.reduce_mem_usage(test_df)

    train_df = remove_outliers(
        train_df,
        enabled=cfg.preprocessor.remove_outliers,
        outlier_ids=cfg.preprocessor.outlier_ids,
    )

    X_train = train_df.drop(columns=[cfg.data.target_column])
    y_train = transform_target(
        train_df[cfg.data.target_column],
        cfg.data.target_transform,
    )

    if cfg.run.mode == "ensemble":
        ensemble_model = Ensemble(
            members=OmegaConf.to_container(
                cfg.ensemble.members,
                resolve=True,
            ),
            base_preprocessor_params=OmegaConf.to_container(
                cfg.preprocessor,
                resolve=True,
            ),
            method=cfg.ensemble.method,
            ridge_alpha=cfg.ensemble.ridge_alpha,
            n_splits=cfg.k_fold.n_splits,
            shuffle=cfg.k_fold.shuffle,
            random_state=cfg.k_fold.random_state,
        )

        cv_results = ensemble_model.evaluate_cv(X_train, y_train)

        save_experiment(
            model_name=f"ensemble_{cfg.ensemble.method}",
            model_params=OmegaConf.to_container(
                cfg.ensemble,
                resolve=True,
            ),
            preprocessor_params=OmegaConf.to_container(
                cfg.preprocessor,
                resolve=True,
            ),
            cv_results=cv_results,
        )

        ensemble_model.fit(X_train, y_train)

        Path("models").mkdir(exist_ok=True)
        ensemble_model.save("models/ensemble.pkl")

        predictions = ensemble_model.predict(test_df)

        create_submission(
            test_df,
            predictions,
            target_transform=cfg.data.target_transform,
        )

        return

    preprocessor_factory = lambda: DataPreprocessor(
        **OmegaConf.to_container(
            cfg.preprocessor,
            resolve=True,
        )
    )

    model_factory = get_model_factory(cfg)

    grid_search = tune_model(
        X_train,
        y_train,
        preprocessor_factory,
        model_factory,
    )

    best_params = {
        key.replace("model__", ""): value
        for key, value in grid_search.best_params_.items()
    }

    model_factory = get_model_factory(cfg, best_params)

    cv_results = cross_validate_model(
        X_train,
        y_train,
        preprocessor_factory=preprocessor_factory,
        model_factory=model_factory,
        model_name=cfg.model.name,
        model_params=best_params,
    )

    save_experiment(
        model_name=cfg.model.name,
        model_params=best_params,
        preprocessor_params=OmegaConf.to_container(
            cfg.preprocessor,
            resolve=True,
        ),
        cv_results=cv_results,
    )

    train_final_model(
        X_train,
        y_train,
        preprocessor_factory=preprocessor_factory,
        model_factory=model_factory,
    )

    predictions = predict(test_df)

    create_submission(
        test_df,
        predictions,
        target_transform=cfg.data.target_transform,
    )


if __name__ == "__main__":
    main()