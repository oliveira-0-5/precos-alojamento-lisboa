"""Compare validation schemes: `uv run python -m lisbon_pricing.compare_splits`."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lisbon_pricing.config import PROCESSED_DIR, REPORTS_DIR, SEED, list_snapshots
from lisbon_pricing.features import build_features
from lisbon_pricing.metrics import price_metrics
from lisbon_pricing.models import make_lightgbm
from lisbon_pricing.plotting import BLUE, MUTED, save, set_style
from lisbon_pricing.splits import (
    Split,
    host_folds,
    random_folds,
    spatial_folds,
    split_test,
    to_metres,
)

LOCATION = ["freguesia", "latitude", "longitude", "distance_centre_km", "review_scores_location"]
REPEATS = 5


def out_of_fold(X: pd.DataFrame, y: pd.Series, folds: list[Split]) -> np.ndarray:
    """Predict each listing with a model that did not see it."""
    predicted = np.full(len(X), np.nan)
    for train, test in folds:
        model = make_lightgbm().fit(X.iloc[train], y.iloc[train])
        predicted[test] = model.predict(X.iloc[test])
    return predicted


def compare(listings: pd.DataFrame, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Score the same model under each scheme.

    Removing shared hosts shrinks the training set, which alone increases the error. To
    isolate the effect of the separation, every model trains on the same number of rows.
    """
    schemes = {
        "Aleatória": random_folds(listings),
        "Por células": spatial_folds(listings, separate_hosts=False),
        "Por anfitrião": host_folds(listings),
        "Por células e anfitrião": spatial_folds(listings),
    }
    size = min(len(train) for folds in schemes.values() for train, _ in folds)
    rng = np.random.default_rng(SEED)
    rows = []
    for name, folds in schemes.items():
        scores = []
        for _ in range(REPEATS):
            equal = [(rng.choice(train, size, replace=False), test) for train, test in folds]
            scores.append(price_metrics(y, out_of_fold(X, y, equal)))
        mean, spread = pd.DataFrame(scores).mean(), pd.DataFrame(scores)["mae_eur"].std()
        rows.append({"esquema": name, **mean, "mae_dp": spread, "n_treino": size})
    return pd.DataFrame(rows).set_index("esquema")


def correlation_by_distance(
    listings: pd.DataFrame, X: pd.DataFrame, y: pd.Series, pairs: int = 4_000_000
) -> pd.Series:
    """Correlation between the prices of two listings of different hosts, by distance.

    Uses what is left after a model without location, so it does not just show that
    similar flats are near each other.
    """
    residual = y - out_of_fold(X.drop(columns=LOCATION), y, host_folds(listings))
    z = ((residual - residual.mean()) / residual.std()).to_numpy()
    first, second = np.random.default_rng(SEED).integers(0, len(z), (2, pairs))
    hosts, position = listings["host_group"].to_numpy(), to_metres(listings)
    different = hosts[first] != hosts[second]
    first, second = first[different], second[different]
    distance = np.linalg.norm(position[first] - position[second], axis=1)
    edges = [0, 100, 250, 500, 750, 1000, 1500, 2000, 3000, 5000]
    centres = [(a + b) / 2 for a, b in zip(edges, edges[1:], strict=False)]
    bins = pd.cut(distance, edges, labels=centres)
    return pd.Series(z[first] * z[second]).groupby(bins, observed=True).mean()


def plot(scores: pd.DataFrame, correlation: pd.Series) -> None:
    set_style()
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.4))
    left.plot(correlation.index.astype(float), correlation, color=BLUE, linewidth=2, marker="o")
    left.axhline(0, color=MUTED, linewidth=0.8)
    left.set(title="Semelhança de preços por distância", xlabel="Distância entre anúncios (m)")
    left.set_ylabel("Correlação")

    ordered = scores[::-1]
    right.barh(ordered.index, ordered["mae_eur"], color=BLUE, height=0.6)
    for i, value in enumerate(ordered["mae_eur"]):
        right.annotate(
            f"{value:.1f} €", (value, i), xytext=(5, 0), textcoords="offset points", va="center"
        )
    right.margins(x=0.15)
    right.grid(axis="y", visible=False)
    right.set(title="Erro médio (MAE) medido por cada validação", xlabel="€ por noite")
    fig.tight_layout()
    save(fig, "09_validacao")


def main() -> None:
    listings = pd.read_parquet(PROCESSED_DIR / f"listings_{list_snapshots()[-1].name}.parquet")
    development, test = split_test(listings)
    print(f"Development: {len(development)}  Test: {len(test)}  Total: {len(listings)}")

    listings = listings.iloc[development].reset_index(drop=True)
    X, y = build_features(listings), np.log(listings["price_night"])
    scores, correlation = compare(listings, X, y), correlation_by_distance(listings, X, y)
    scores.round(4).to_csv(REPORTS_DIR / "validacao.csv")
    plot(scores, correlation)
    print(scores.round(3).to_string(), correlation.round(3).to_string(), sep="\n\n")


if __name__ == "__main__":
    main()
