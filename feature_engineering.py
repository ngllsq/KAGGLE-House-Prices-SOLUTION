class FeatureEngineer:
    def __init__(
        self,
        use_total_sf=False,
        use_total_bathrooms=False,
        use_total_porch_sf=False,
        use_house_age=False,
        use_remodel_age=False,
        use_has_garage=False,
        use_has_basement=False,
        use_has_fireplace=False,
        use_has_pool=False,
    ):
        self.use_total_sf = use_total_sf
        self.use_total_bathrooms = use_total_bathrooms
        self.use_total_porch_sf = use_total_porch_sf
        self.use_house_age = use_house_age
        self.use_remodel_age = use_remodel_age
        self.use_has_garage = use_has_garage
        self.use_has_basement = use_has_basement
        self.use_has_fireplace = use_has_fireplace
        self.use_has_pool = use_has_pool

    @staticmethod
    def _require_columns(df, columns, feature_name):
        missing_columns = sorted(set(columns) - set(df.columns))

        if missing_columns:
            raise KeyError(
                f"Cannot create '{feature_name}'. "
                f"Missing columns: {missing_columns}."
            )

    def transform(self, df):
        X = df.copy()

        if self.use_total_sf:
            columns = ["TotalBsmtSF", "1stFlrSF", "2ndFlrSF"]
            self._require_columns(X, columns, "TotalSF")
            X["TotalSF"] = X[columns].fillna(0).sum(axis=1)

        if self.use_total_bathrooms:
            columns = [
                "FullBath",
                "HalfBath",
                "BsmtFullBath",
                "BsmtHalfBath",
            ]
            self._require_columns(X, columns, "TotalBathrooms")

            X["TotalBathrooms"] = (
                X["FullBath"].fillna(0)
                + 0.5 * X["HalfBath"].fillna(0)
                + X["BsmtFullBath"].fillna(0)
                + 0.5 * X["BsmtHalfBath"].fillna(0)
            )

        if self.use_total_porch_sf:
            columns = [
                "OpenPorchSF",
                "EnclosedPorch",
                "3SsnPorch",
                "ScreenPorch",
                "WoodDeckSF",
            ]
            self._require_columns(X, columns, "TotalPorchSF")
            X["TotalPorchSF"] = X[columns].fillna(0).sum(axis=1)

        if self.use_house_age:
            columns = ["YrSold", "YearBuilt"]
            self._require_columns(X, columns, "HouseAge")
            X["HouseAge"] = X["YrSold"] - X["YearBuilt"]

        if self.use_remodel_age:
            columns = ["YrSold", "YearRemodAdd"]
            self._require_columns(X, columns, "RemodelAge")
            X["RemodelAge"] = (
                X["YrSold"] - X["YearRemodAdd"]
            )

        if self.use_has_garage:
            self._require_columns(X, ["GarageArea"], "HasGarage")
            X["HasGarage"] = (
                X["GarageArea"].fillna(0) > 0
            ).astype(int)

        if self.use_has_basement:
            self._require_columns(
                X,
                ["TotalBsmtSF"],
                "HasBasement",
            )
            X["HasBasement"] = (
                X["TotalBsmtSF"].fillna(0) > 0
            ).astype(int)

        if self.use_has_fireplace:
            self._require_columns(
                X,
                ["Fireplaces"],
                "HasFireplace",
            )
            X["HasFireplace"] = (
                X["Fireplaces"].fillna(0) > 0
            ).astype(int)

        if self.use_has_pool:
            self._require_columns(X, ["PoolArea"], "HasPool")
            X["HasPool"] = (
                X["PoolArea"].fillna(0) > 0
            ).astype(int)

        return X