"""Choose features and parameters: `uv run python -m lisbon_pricing.select_model`.

Everything here uses spatial cross-validation on the development set only.
"""

import json
from functools import partial

import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import ParameterSampler

from lisbon_pricing.config import REPORTS_DIR, SEED
from lisbon_pricing.crossval import out_of_fold
from lisbon_pricing.data import load_development
from lisbon_pricing.features import AMENITY_PATTERNS, MODEL_FEATURES, NOT_USEFUL, build_features
from lisbon_pricing.metrics import pinball_loss, price_metrics
from lisbon_pricing.models import (
    LGBM_PARAMS,
    QUANTILES,
    TUNED_PARAMS_FILE,
    make_lightgbm,
    make_quantile,
)
from lisbon_pricing.splits import Split, spatial_folds

SEEDS = range(5)  # the model is slightly random, so each variant is averaged over 5 seeds
CANDIDATES = 40

REVIEWS = [
    "number_of_reviews",
    "number_of_reviews_ltm",
    "review_scores_rating",
    "review_scores_cleanliness",
    "review_scores_location",
]
HOST = ["host_listings", "host_years", "is_superhost"]
QUOTE = ["quote_nights", "quote_weekend_share", "quote_lead_days"]
PLACE = ["freguesia", "latitude", "longitude", "distance_centre_km"]

SEARCH_SPACE = {
    "n_estimators": [300, 500, 800, 1200],
    "learning_rate": [0.015, 0.03, 0.05],
    "num_leaves": [7, 15, 31],
    "min_child_samples": [10, 20, 40],
    "subsample": [0.6, 0.8],
    "colsample_bytree": [0.3, 0.5, 0.8],
    "reg_lambda": [0.0, 1.0, 10.0],
}


def compare_features(
    listings: pd.DataFrame, X: pd.DataFrame, y: pd.Series, folds: list[Split]
) -> pd.DataFrame:
    """Error of the same model with one group of features added or removed."""
    variants = {
        "Todas": X,
        "Todas + preço dos vizinhos": X,
        "Sem reviews": X.drop(columns=REVIEWS),
        "Sem anfitrião": X.drop(columns=HOST),
        "Sem condições da cotação": X.drop(columns=QUOTE),
        "Sem comodidades": X.drop(columns=[*AMENITY_PATTERNS, "amenity_count"]),
        "Sem localização": X.drop(columns=PLACE),
        "Sem freguesia": X.drop(columns="freguesia"),
        "Sem anfitrião nem freguesia (final)": X.drop(columns=NOT_USEFUL),
    }

    def score(name: str, seed: int) -> dict[str, object]:
        neighbours = listings if "vizinhos" in name else None
        model = partial(make_lightgbm, random_state=seed)
        predicted = out_of_fold(model, variants[name], y, folds, neighbours)
        return {"variante": name, **price_metrics(y, predicted)}

    scores = pd.DataFrame(
        Parallel(n_jobs=8)(delayed(score)(name, seed) for name in variants for seed in SEEDS)
    )
    grouped = scores.groupby("variante", sort=False)
    return grouped.mean().assign(mae_dp=grouped["mae_eur"].std())


def tune(candidates: list[dict], X: pd.DataFrame, y: pd.Series, folds: list[Split]) -> pd.DataFrame:
    """Score each candidate. One set of parameters serves the three quantiles, for simplicity."""

    def score(params: dict[str, object], quantile: float) -> float:
        predicted = out_of_fold(partial(make_quantile, quantile, params), X, y, folds)
        return pinball_loss(y, predicted, quantile)

    jobs = [(params, quantile) for params in candidates for quantile in QUANTILES.values()]
    losses = Parallel(n_jobs=8)(delayed(score)(*job) for job in jobs)
    table = pd.DataFrame(candidates)
    per_quantile = [losses[i : i + len(QUANTILES)] for i in range(0, len(losses), len(QUANTILES))]
    table[[f"pinball_{name}" for name in QUANTILES]] = per_quantile
    table["pinball"] = table[[f"pinball_{name}" for name in QUANTILES]].mean(axis=1)
    return table.sort_values("pinball")


def main() -> None:
    listings, y = load_development()
    X, folds = build_features(listings), spatial_folds(listings)

    features = compare_features(listings, X, y, folds)
    features.round(4).to_csv(REPORTS_DIR / "selecao_features.csv")
    print(features.round(3).to_string())

    sampled = ParameterSampler(SEARCH_SPACE, CANDIDATES, random_state=SEED)
    candidates = [LGBM_PARAMS, *sampled]
    search = tune(candidates, X[MODEL_FEATURES], y, folds)
    search.round(5).to_csv(REPORTS_DIR / "afinacao.csv", index=False)
    print(search.head(8).round(4).to_string())
    print("Starting point:", search.loc[0, "pinball"])

    # The index of the table is the position in the list of candidates.
    params = LGBM_PARAMS | candidates[search.index[0]]
    TUNED_PARAMS_FILE.write_text(json.dumps(params, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
