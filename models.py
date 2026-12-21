import pandas as pd

from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from omegaconf import OmegaConf
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from dnn import TorchMLPRegressor


class AutoCatBoostRegressor(CatBoostRegressor):
    def fit(self, X, y=None, **kwargs):
        if isinstance(X, pd.DataFrame):
            categorical_columns = X.select_dtypes(
                include=["object", "category"]
            ).columns.tolist()

            if categorical_columns and "cat_features" not in kwargs:
                kwargs["cat_features"] = categorical_columns

        return super().fit(X, y, **kwargs)


def get_model_factory(cfg, model_params=None):
    model_name = cfg.model.name

    params = OmegaConf.to_container(
        cfg.model.params[model_name],
        resolve=True,
    )

    if model_params is not None:
        params.update(model_params)

    return lambda: create_model(model_name, params)


def create_model(model_name, params):
    models = {
        "linear_regression": LinearRegression,
        "lasso": Lasso,
        "ridge": Ridge,
        "elastic_net": ElasticNet,
        "knn": KNeighborsRegressor,
        "decision_tree": DecisionTreeRegressor,
        "random_forest": RandomForestRegressor,
        "catboost": AutoCatBoostRegressor,
        "lightgbm": LGBMRegressor,
        "xgboost": XGBRegressor,
        "dnn": TorchMLPRegressor,
    }

    if model_name not in models:
        raise ValueError(f"Unknown model: {model_name}")

    return models[model_name](**dict(params))