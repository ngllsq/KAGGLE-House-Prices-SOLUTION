from copy import deepcopy

import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import KFold
from sklearn.ensemble import VotingRegressor

from models import create_model
from preprocessing import DataPreprocessor


class Ensemble:
    def __init__(
        self,
        members,
        base_preprocessor_params,
        method="average",
        weights=None,
        ridge_alpha=1.0,
        n_splits=5,
        shuffle=True,
        random_state=42,
    ):
        self.members = members
        self.base_preprocessor_params = base_preprocessor_params
        self.method = method
        self.weights = weights
        self.ridge_alpha = ridge_alpha
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state

    def _make_preprocessor(self, member):
        params = deepcopy(self.base_preprocessor_params)
        params.update(member.get("preprocessor", {}))

        return DataPreprocessor(**params)

    def _fit_member(self, member, X_train, y_train):
        preprocessor = self._make_preprocessor(member)

        X_train_processed = preprocessor.fit_transform(X_train)

        model = create_model(
            model_name=member["name"],
            params=member["params"],
        )

        model.fit(X_train_processed, y_train)

        return preprocessor, model

    def _get_oof_predictions(self, X, y):
        cv = KFold(
            n_splits=self.n_splits,
            shuffle=self.shuffle,
            random_state=self.random_state,
        )

        oof_predictions = np.zeros(
            (len(X), len(self.members))
        )

        fold_indices = np.zeros(len(X), dtype=int)

        for fold, (train_idx, val_idx) in enumerate(
            cv.split(X),
            start=1,
        ):
            X_fold_train = X.iloc[train_idx]
            y_fold_train = y.iloc[train_idx]
            X_fold_val = X.iloc[val_idx]

            fold_indices[val_idx] = fold

            for member_idx, member in enumerate(self.members):
                preprocessor, model = self._fit_member(
                    member,
                    X_fold_train,
                    y_fold_train,
                )

                X_fold_val_processed = preprocessor.transform(
                    X_fold_val
                )

                oof_predictions[val_idx, member_idx] = (
                    model.predict(X_fold_val_processed)
                )

        return oof_predictions, fold_indices

    def _create_meta_model(self):
        if self.method == "stacking_linear":
            return LinearRegression()

        if self.method == "stacking_ridge":
            return Ridge(alpha=self.ridge_alpha)

        raise ValueError(
            "Meta-model is available only for "
            "stacking_linear or stacking_ridge."
        )

    def evaluate_cv(self, X, y):
        oof_predictions, fold_indices = (
            self._get_oof_predictions(X, y)
        )

        if self.method == "average":
            predictions = oof_predictions.mean(axis=1)

        elif self.method in (
            "stacking_linear",
            "stacking_ridge",
        ):
            cv = KFold(
                n_splits=self.n_splits,
                shuffle=self.shuffle,
                random_state=self.random_state,
            )

            predictions = np.zeros(len(X))

            for train_idx, val_idx in cv.split(oof_predictions):
                meta_model = self._create_meta_model()

                meta_model.fit(
                    oof_predictions[train_idx],
                    y.iloc[train_idx],
                )

                predictions[val_idx] = meta_model.predict(
                    oof_predictions[val_idx]
                )

        else:
            raise ValueError(
                "method must be: average, stacking_linear "
                "or stacking_ridge."
            )

        scores = []

        for fold in range(1, self.n_splits + 1):
            fold_mask = fold_indices == fold

            rmse = root_mean_squared_error(
                y.iloc[fold_mask],
                predictions[fold_mask],
            )

            scores.append(rmse)

        return pd.DataFrame({
            "Fold": range(1, self.n_splits + 1),
            "RMSE": scores,
        })

    def fit(self, X, y):
        if self.method in (
            "stacking_linear",
            "stacking_ridge",
        ):
            oof_predictions, _ = self._get_oof_predictions(X, y)

            self.meta_model_ = self._create_meta_model()

            self.meta_model_.fit(oof_predictions, y)

        self.fitted_members_ = []

        for member in self.members:
            preprocessor, model = self._fit_member(
                member,
                X,
                y,
            )

            self.fitted_members_.append({
                "name": member["name"],
                "preprocessor": preprocessor,
                "model": model,
            })

        return self

    def predict(self, X):
        predictions = []

        for member in self.fitted_members_:
            X_processed = member["preprocessor"].transform(X)

            predictions.append(
                member["model"].predict(X_processed)
            )

        predictions = np.column_stack(predictions)

        if self.method == "average":
            return predictions.mean(axis=1)

        if self.method in (
            "stacking_linear",
            "stacking_ridge",
        ):
            return self.meta_model_.predict(predictions)

        raise ValueError(f"Unknown method: {self.method}")

    def save(self, path="models/ensemble.pkl"):
        joblib.dump(self, path)