"""Models that predict the log of the nightly price."""

import json

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.compose import make_column_selector, make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from lisbon_pricing.config import REPORTS_DIR, SEED

# Reasonable starting values, used to compare splits and features before tuning.
LGBM_PARAMS = {
    "n_estimators": 400,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 20,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
}


def make_lightgbm(**changes: object) -> LGBMRegressor:
    params = LGBM_PARAMS | {"random_state": SEED} | changes
    # One thread per model: the data is small, so it is faster to train models in parallel.
    return LGBMRegressor(**params, n_jobs=1, deterministic=True, force_col_wise=True, verbose=-1)


QUANTILES = {"low": 0.1, "mid": 0.5, "high": 0.9}
COVERAGE = 0.8
TUNED_PARAMS_FILE = REPORTS_DIR / "parametros.json"


def make_quantile(quantile: float, params: dict[str, object] | None = None) -> LGBMRegressor:
    """LightGBM for one quantile. Uses the tuned parameters unless others are given."""
    if params is None:
        params = json.loads(TUNED_PARAMS_FILE.read_text())
    return make_lightgbm(**params, objective="quantile", alpha=quantile)


def make_ridge(alpha: float = 10.0) -> Pipeline:
    """Linear baseline. Missing values are filled with medians learned in training."""
    numeric = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    categorical = OneHotEncoder(handle_unknown="ignore")
    columns = make_column_transformer(
        (numeric, make_column_selector(dtype_include="number")),
        (categorical, make_column_selector(dtype_include="category")),
    )
    return make_pipeline(columns, Ridge(alpha=alpha))


class MedianBaseline:
    """Median price of the parish and room type: what someone could look up in a table."""

    MIN_LISTINGS = 5  # with fewer, fall back to the median of the room type

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "MedianBaseline":
        groups = y.groupby([X["freguesia"], X["room_type"]], observed=True)
        self.by_parish_ = groups.median()[groups.size() >= self.MIN_LISTINGS]
        self.by_type_ = y.groupby(X["room_type"], observed=True).median()
        self.overall_ = y.median()
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        keys = pd.MultiIndex.from_frame(X[["freguesia", "room_type"]].astype(str))
        by_parish = pd.Series(self.by_parish_.reindex(keys).to_numpy(), index=X.index)
        by_type = X["room_type"].astype(str).map(self.by_type_)
        return by_parish.fillna(by_type).fillna(self.overall_).to_numpy()


class PriceModel:
    """Price estimate (median) with a 10-90 interval, in log price.

    Quantile models tend to give intervals that are too narrow on new data. `margin` fixes
    it: it widens both ends by the amount needed to cover 80% of listings the models did not
    train on (conformalized quantile regression). A negative margin narrows the interval.
    """

    def __init__(self, margin: float = 0.0) -> None:
        self.margin = margin

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "PriceModel":
        self.models_ = {name: make_quantile(q).fit(X, y) for name, q in QUANTILES.items()}
        return self

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        raw = {name: model.predict(X) for name, model in self.models_.items()}
        return finish_interval(pd.DataFrame(raw, index=X.index), self.margin)


def finish_interval(raw: pd.DataFrame, margin: float) -> pd.DataFrame:
    """Apply the margin and make sure low <= mid <= high, as the models are independent."""
    return pd.DataFrame(
        {
            "low": np.minimum(raw["low"] - margin, raw["mid"]),
            "mid": raw["mid"],
            "high": np.maximum(raw["high"] + margin, raw["mid"]),
        }
    )


def conformal_margin(y: pd.Series, raw: pd.DataFrame, coverage: float = COVERAGE) -> float:
    """Margin that makes the intervals cover the given share of out-of-fold listings."""
    # Distance to the nearest end of the interval: positive outside, negative inside.
    miss = np.maximum(raw["low"] - y, y - raw["high"])
    level = min(1.0, np.ceil((len(y) + 1) * coverage) / len(y))
    return float(np.quantile(miss, level, method="higher"))
