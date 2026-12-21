import numpy as np
import pandas as pd

from omegaconf import OmegaConf
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import StratifiedKFold

from logger import setup_logger


cfg = OmegaConf.load("config.yaml")
logger = setup_logger()


def create_regression_folds(
    y,
    n_splits=5,
    shuffle=True,
    random_state=42,
    n_bins=10,
):
    """
    Создаёт стратифицированные фолды для задачи регрессии.

    Непрерывный target преобразуется в квантильные ценовые группы,
    поэтому в каждом фолде будет примерно одинаковая доля
    дешёвых, средних и дорогих домов.
    """
    y_series = pd.Series(y).reset_index(drop=True)

    y_bins = pd.qcut(
        y_series,
        q=n_bins,
        labels=False,
        duplicates="drop",
    )

    bin_counts = y_bins.value_counts()

    if bin_counts.min() < n_splits:
        raise ValueError(
            "Some target bins have fewer samples than n_splits. "
            "Reduce n_bins or n_splits."
        )

    cv = StratifiedKFold(
        n_splits=n_splits,
        shuffle=shuffle,
        random_state=random_state,
    )

    return list(
        cv.split(
            X=np.zeros(len(y_series)),
            y=y_bins,
        )
    )


def cross_validate_model(
    X,
    y,
    preprocessor_factory,
    model_factory,
    model_name=None,
    model_params=None,
    n_splits=cfg.k_fold.n_splits,
    shuffle=cfg.k_fold.shuffle,
    random_state=cfg.k_fold.random_state,
):
    folds = create_regression_folds(
        y=y,
        n_splits=n_splits,
        shuffle=shuffle,
        random_state=random_state,
        n_bins=10,
    )

    scores = []

    logger.info(f"Model: {model_name}")
    logger.info(f"Parameters: {model_params}")

    for fold, (train_idx, val_idx) in enumerate(
        folds,
        start=1,
    ):
        logger.info(
            f"--------------- "
            f"Starting fold {fold}/{n_splits} "
            f"---------------"
        )

        X_fold_train = X.iloc[train_idx]
        X_fold_val = X.iloc[val_idx]

        y_fold_train = y.iloc[train_idx]
        y_fold_val = y.iloc[val_idx]

        preprocessor = preprocessor_factory()

        X_fold_train_processed = preprocessor.fit_transform(
            X_fold_train
        )

        X_fold_val_processed = preprocessor.transform(
            X_fold_val
        )

        model = model_factory()

        try:
            model.fit(
                X_fold_train_processed,
                y_fold_train,
            )

        except Exception:
            logger.exception(
                f"Error during training on fold {fold}"
            )
            raise

        predictions = model.predict(X_fold_val_processed)

        rmse = root_mean_squared_error(
            y_fold_val,
            predictions,
        )

        scores.append(rmse)

        logger.info(
            f"Fold {fold}/{n_splits} | RMSE: {rmse:.5f}"
        )

    results = pd.DataFrame({
        "Fold": range(1, n_splits + 1),
        "RMSE": scores,
    })

    logger.info("CV results")
    logger.info(f"Mean RMSE: {np.mean(scores):.5f}")
    logger.info(
        f"Std RMSE: {np.std(scores, ddof=1):.5f}"
    )

    return results