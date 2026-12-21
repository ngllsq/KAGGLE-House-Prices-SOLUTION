import numpy as np
import pandas as pd

from sklearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    StandardScaler,
)

from feature_engineering import FeatureEngineer


def remove_outliers(df, enabled=False, outlier_ids=None):
    """
    Удаляет указанные строки только из train-датасета.
    """
    if not enabled:
        return df.copy()

    if "Id" not in df.columns:
        raise KeyError("Column 'Id' is required to remove outliers.")

    return df.loc[~df["Id"].isin(outlier_ids or [])].copy()


class DataPreprocessor:
    def __init__(
        self,
        remove_outliers=False,
        outlier_ids=None,
        use_feature_engineering=False,
        use_total_sf=False,
        use_total_bathrooms=False,
        use_total_porch_sf=False,
        use_house_age=False,
        use_remodel_age=False,
        use_has_garage=False,
        use_has_basement=False,
        use_has_fireplace=False,
        use_has_pool=False,
        drop_id=True,
        missing_value_mode="baseline",
        numeric_default_strategy="median",
        categorical_default_strategy="mode",
        missing_strategies=None,
        log_transform_columns=None,
        encode_categoricals=True,
        scale=False,
    ):
        self.remove_outliers = remove_outliers
        self.outlier_ids = outlier_ids or []

        self.use_feature_engineering = use_feature_engineering
        self.use_total_sf = use_total_sf
        self.use_total_bathrooms = use_total_bathrooms
        self.use_total_porch_sf = use_total_porch_sf
        self.use_house_age = use_house_age
        self.use_remodel_age = use_remodel_age
        self.use_has_garage = use_has_garage
        self.use_has_basement = use_has_basement
        self.use_has_fireplace = use_has_fireplace
        self.use_has_pool = use_has_pool

        self.drop_id = drop_id
        self.missing_value_mode = missing_value_mode
        self.numeric_default_strategy = numeric_default_strategy
        self.categorical_default_strategy = categorical_default_strategy

        self.missing_strategies = self._normalize_missing_strategies(
            missing_strategies
        )
        self.log_transform_columns = log_transform_columns or []

        self.encode_categoricals = encode_categoricals
        self.scale = scale

        self.feature_engineer = None

        if self.use_feature_engineering:
            self.feature_engineer = FeatureEngineer(
                use_total_sf=self.use_total_sf,
                use_total_bathrooms=self.use_total_bathrooms,
                use_total_porch_sf=self.use_total_porch_sf,
                use_house_age=self.use_house_age,
                use_remodel_age=self.use_remodel_age,
                use_has_garage=self.use_has_garage,
                use_has_basement=self.use_has_basement,
                use_has_fireplace=self.use_has_fireplace,
                use_has_pool=self.use_has_pool,
            )

    @staticmethod
    def _normalize_missing_strategies(missing_strategies):
        normalized = {}

        for column, config in (missing_strategies or {}).items():
            if isinstance(config, str):
                normalized[column] = {"strategy": config}
            else:
                normalized[column] = dict(config)

        return normalized

    def _prepare_input(self, df):
        X = df.copy()

        if self.feature_engineer is not None:
            X = self.feature_engineer.transform(X)

        if self.drop_id:
            X = X.drop(columns="Id", errors="ignore")

        return X

    @staticmethod
    def _fill_where(X, condition, column, value):
        if column in X.columns:
            X.loc[condition & X[column].isna(), column] = value

    def _apply_domain_missing_rules(self, X):
        """
        Продвинутая обработка структурных пропусков.

        None    — объекта действительно нет.
        Unknown — объект есть, но характеристика не записана.
        """
        X = X.copy()

        garage_type = X.get(
            "GarageType",
            pd.Series(index=X.index, dtype="object"),
        )
        garage_area = X.get(
            "GarageArea",
            pd.Series(0, index=X.index),
        )
        garage_cars = X.get(
            "GarageCars",
            pd.Series(0, index=X.index),
        )

        no_garage = (
            garage_type.isna()
            & garage_area.fillna(0).eq(0)
            & garage_cars.fillna(0).eq(0)
        )

        for column in (
            "GarageType",
            "GarageFinish",
            "GarageQual",
            "GarageCond",
        ):
            self._fill_where(X, no_garage, column, "None")

        for column in (
            "GarageYrBlt",
            "GarageArea",
            "GarageCars",
        ):
            self._fill_where(X, no_garage, column, 0)

        total_bsmt = X.get(
            "TotalBsmtSF",
            pd.Series(0, index=X.index),
        )

        no_basement = total_bsmt.fillna(0).eq(0)
        has_basement = ~no_basement

        for column in (
            "BsmtQual",
            "BsmtCond",
            "BsmtExposure",
            "BsmtFinType1",
            "BsmtFinType2",
        ):
            self._fill_where(X, no_basement, column, "None")

        for column in (
            "BsmtFinSF1",
            "BsmtFinSF2",
            "BsmtUnfSF",
            "TotalBsmtSF",
            "BsmtFullBath",
            "BsmtHalfBath",
        ):
            self._fill_where(X, no_basement, column, 0)

        bsmt_fin_sf2 = X.get(
            "BsmtFinSF2",
            pd.Series(0, index=X.index),
        )

        no_second_finished_part = bsmt_fin_sf2.fillna(0).eq(0)

        self._fill_where(
            X,
            no_second_finished_part,
            "BsmtFinType2",
            "None",
        )

        # Например, BsmtExposure у Id 333:
        # подвал есть, но информация о характеристике потеряна.
        for column in (
            "BsmtQual",
            "BsmtCond",
            "BsmtExposure",
            "BsmtFinType1",
        ):
            self._fill_where(X, has_basement, column, "Unknown")

        pool_area = X.get(
            "PoolArea",
            pd.Series(0, index=X.index),
        )

        no_pool = pool_area.fillna(0).eq(0)
        self._fill_where(X, no_pool, "PoolQC", "None")
        self._fill_where(X, ~no_pool, "PoolQC", "Unknown")

        fireplaces = X.get(
            "Fireplaces",
            pd.Series(0, index=X.index),
        )

        no_fireplace = fireplaces.fillna(0).eq(0)
        self._fill_where(X, no_fireplace, "FireplaceQu", "None")
        self._fill_where(X, ~no_fireplace, "FireplaceQu", "Unknown")

        for column in (
            "Alley",
            "Fence",
            "MiscFeature",
        ):
            self._fill_where(
                X,
                pd.Series(True, index=X.index),
                column,
                "None",
            )

        if "MasVnrType" in X.columns and "MasVnrArea" in X.columns:
            missing_type = X["MasVnrType"].isna()
            zero_area = X["MasVnrArea"].fillna(0).eq(0)
            missing_area = X["MasVnrArea"].isna()

            # Нет облицовки: тип отсутствует, площадь равна нулю.
            self._fill_where(
                X,
                missing_type & zero_area,
                "MasVnrType",
                "None",
            )

            # Облицовка есть, но её тип не записан.
            self._fill_where(
                X,
                missing_type & ~zero_area,
                "MasVnrType",
                "Unknown",
            )

            # Восемь строк, где и тип, и площадь пропущены:
            # принимаем рабочую гипотезу, что облицовки нет.
            self._fill_where(
                X,
                missing_area & X["MasVnrType"].eq("None"),
                "MasVnrArea",
                0,
            )

        return X

    @staticmethod
    def _fallback_value(series):
        if pd.api.types.is_numeric_dtype(series):
            return 0

        return "None"

    def _get_default_strategy(self, series):
        if pd.api.types.is_numeric_dtype(series):
            return {
                "strategy": self.numeric_default_strategy,
            }

        return {
            "strategy": self.categorical_default_strategy,
        }

    def _get_strategy(self, column, series):
        return self.missing_strategies.get(
            column,
            self._get_default_strategy(series),
        )

    def _fit_fill_value(self, series, strategy):
        non_missing = series.dropna()

        if non_missing.empty:
            return self._fallback_value(series)

        if strategy == "median":
            return non_missing.median()

        if strategy == "mean":
            return non_missing.mean()

        if strategy == "mode":
            return non_missing.mode().iloc[0]

        raise ValueError(
            f"Strategy '{strategy}' does not use a learned value."
        )

    def _fill_missing_values(self, X, fit=False):
        X = X.copy()

        if self.missing_value_mode == "domain":
            X = self._apply_domain_missing_rules(X)

        elif self.missing_value_mode != "baseline":
            raise ValueError(
                "missing_value_mode must be 'baseline' or 'domain'."
            )

        for column in X.columns:
            config = self._get_strategy(column, X[column])
            strategy = config["strategy"]

            if strategy == "constant":
                if "value" not in config:
                    raise ValueError(
                        f"Column '{column}' uses constant strategy "
                        "but has no configured value."
                    )

                X[column] = X[column].fillna(config["value"])
                continue

            if strategy == "group_median":
                group_column = config.get("group_column")

                if group_column is None:
                    raise ValueError(
                        f"Column '{column}' uses group_median "
                        "without group_column."
                    )

                if group_column not in X.columns:
                    raise KeyError(
                        f"Column '{group_column}' is required "
                        f"to fill '{column}'."
                    )

                if fit:
                    self.group_medians_[column] = X.groupby(
                        group_column
                    )[column].median()

                    fallback = X[column].median()

                    if pd.isna(fallback):
                        fallback = self._fallback_value(X[column])

                    self.group_fallbacks_[column] = fallback

                group_values = X[group_column].map(
                    self.group_medians_[column]
                )

                X[column] = X[column].fillna(group_values)
                X[column] = X[column].fillna(
                    self.group_fallbacks_[column]
                )
                continue

            if strategy not in ("median", "mean", "mode"):
                raise ValueError(
                    f"Unknown strategy '{strategy}' for '{column}'."
                )

            if fit:
                self.fill_values_[column] = self._fit_fill_value(
                    X[column],
                    strategy,
                )

            X[column] = X[column].fillna(
                self.fill_values_[column]
            )

        return X

    def _apply_log_transform(self, X):
        X = X.copy()

        for column in self.log_transform_columns:
            if column in X.columns:
                X[column] = np.log1p(X[column].clip(lower=0))

        return X

    def fit(self, df_train):
        X = self._prepare_input(df_train)

        self.input_columns_ = X.columns.tolist()
        self.fill_values_ = {}
        self.group_medians_ = {}
        self.group_fallbacks_ = {}

        X = self._fill_missing_values(X, fit=True)
        X = self._apply_log_transform(X)

        self.num_columns_ = X.select_dtypes(
            include="number"
        ).columns.tolist()

        self.cat_columns_ = X.select_dtypes(
            include=["object", "category"]
        ).columns.tolist()

        if self.encode_categoricals:
            self.encoder_ = OneHotEncoder(
                drop="first",
                handle_unknown="ignore",
                sparse_output=False,
            )
            self.encoder_.fit(X[self.cat_columns_])

        if self.scale == "StandardScaler":
            self.scaler_ = StandardScaler().fit(
                X[self.num_columns_]
            )

        elif self.scale == "MinMaxScaler":
            self.scaler_ = MinMaxScaler().fit(
                X[self.num_columns_]
            )

        return self

    def transform(self, df):
        X = self._prepare_input(df)

        X = X.reindex(columns=self.input_columns_)

        X = self._fill_missing_values(X, fit=False)
        X = self._apply_log_transform(X)

        numeric = X[self.num_columns_].copy()
        categorical = X[self.cat_columns_].copy()

        if self.scale in ("StandardScaler", "MinMaxScaler"):
            numeric = pd.DataFrame(
                self.scaler_.transform(numeric),
                columns=self.num_columns_,
                index=X.index,
            )

        if not self.encode_categoricals:
            return pd.concat(
                [numeric, categorical],
                axis=1,
            )

        encoded = pd.DataFrame(
            self.encoder_.transform(categorical),
            columns=self.encoder_.get_feature_names_out(
                self.cat_columns_
            ),
            index=X.index,
        )

        return pd.concat([numeric, encoded], axis=1)

    def fit_transform(self, X_train, y=None):
        self.fit(X_train)
        return self.transform(X_train)