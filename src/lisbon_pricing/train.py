"""Compare the models and train the final one: `uv run python -m lisbon_pricing.train`.

Uses spatial cross-validation on the development set only. The test set is not read here.
"""

from functools import partial

import joblib
import pandas as pd
from joblib import Parallel, delayed

from lisbon_pricing.config import MODELS_DIR, REPORTS_DIR
from lisbon_pricing.crossval import out_of_fold
from lisbon_pricing.data import load_development
from lisbon_pricing.features import MODEL_FEATURES, build_features
from lisbon_pricing.metrics import interval_metrics, price_metrics
from lisbon_pricing.models import (
    QUANTILES,
    MedianBaseline,
    PriceModel,
    conformal_margin,
    finish_interval,
    make_quantile,
    make_ridge,
)
from lisbon_pricing.splits import Split, spatial_folds

MODEL_FILE = MODELS_DIR / "price_model.joblib"


def out_of_fold_quantiles(X: pd.DataFrame, y: pd.Series, folds: list[Split]) -> pd.DataFrame:
    """Low, mid and high predictions for listings each model did not see."""
    predictions = Parallel(n_jobs=len(QUANTILES))(
        delayed(out_of_fold)(partial(make_quantile, q), X, y, folds) for q in QUANTILES.values()
    )
    return pd.DataFrame(dict(zip(QUANTILES, predictions, strict=True)), index=X.index)


def train_price_model(
    X: pd.DataFrame, y: pd.Series, folds: list[Split]
) -> tuple[PriceModel, pd.DataFrame]:
    """Calibrate the interval with out-of-fold predictions, then train on all the rows."""
    raw = out_of_fold_quantiles(X, y, folds)
    return PriceModel(margin=conformal_margin(y, raw)).fit(X, y), raw


def main() -> None:
    listings, y = load_development()
    X, folds = build_features(listings), spatial_folds(listings)
    model, raw = train_price_model(X[MODEL_FEATURES], y, folds)

    predictions = {
        "Mediana por freguesia e tipo": out_of_fold(MedianBaseline, X, y, folds),
        "Ridge": out_of_fold(make_ridge, X[MODEL_FEATURES], y, folds),
        "LightGBM": raw["mid"],
    }
    scores = pd.DataFrame({name: price_metrics(y, p) for name, p in predictions.items()}).T
    scores.round(4).to_csv(REPORTS_DIR / "modelos_validacao.csv", index_label="modelo")
    print(scores.round(3).to_string())

    coverage = {"before": finish_interval(raw, 0), "after": finish_interval(raw, model.margin)}
    print(pd.DataFrame({k: interval_metrics(y, v) for k, v in coverage.items()}).round(3))
    print(f"Margin in log price: {model.margin:.4f}")

    joblib.dump(model, MODEL_FILE)


if __name__ == "__main__":
    main()
