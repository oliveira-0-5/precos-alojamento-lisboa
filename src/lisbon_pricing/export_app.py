"""Train on every listing and export the app data: `uv run python -m lisbon_pricing.export_app`.

The evaluation is over at this point, so the app uses all the data available. Its error is
the one measured on the test set with a model trained on fewer listings.
"""

import json

import geopandas as gpd
import numpy as np
import pandas as pd

from lisbon_pricing.config import APP_DATA_DIR, PROCESSED_DIR, REPORTS_DIR
from lisbon_pricing.data import load_listings
from lisbon_pricing.features import MODEL_FEATURES, build_features
from lisbon_pricing.splits import spatial_folds
from lisbon_pricing.train import train_price_model

# Asked in the calculator only as an option, so they start at the typical value.
TYPICAL = [
    "amenity_count",
    "number_of_reviews",
    "number_of_reviews_ltm",
    "review_scores_rating",
    "review_scores_cleanliness",
    "review_scores_location",
]


def parish_summary(listings: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Median price, number of listings and typical location of each parish."""
    groups = listings.groupby("freguesia")
    summary = pd.DataFrame(
        {
            "median_price": groups["price_night"].median().round(),
            "listings": groups.size(),
            # The middle of the listings, not of the area: it avoids parks and the river.
            "latitude": groups["latitude"].median().round(4),
            "longitude": groups["longitude"].median().round(4),
            "location_score": groups["review_scores_location"].median().round(2),
        }
    )
    return summary.to_dict(orient="index")


def main() -> None:
    APP_DATA_DIR.mkdir(exist_ok=True)
    listings = load_listings()
    X, y = build_features(listings)[MODEL_FEATURES], np.log(listings["price_night"])
    model, _ = train_price_model(X, y, spatial_folds(listings))
    for name, quantile_model in model.models_.items():
        text = quantile_model.booster_.model_to_string()
        (APP_DATA_DIR / f"model_{name}.txt").write_text(text, encoding="utf-8", newline="\n")

    scores = pd.read_csv(REPORTS_DIR / "teste_modelos.csv", index_col=0).loc["LightGBM"]
    coverage = pd.read_csv(REPORTS_DIR / "teste_intervalos.csv", index_col=0)
    meta = {
        "margin": model.margin,
        "listings": len(listings),
        "snapshot": listings["last_scraped"].min().strftime("%Y-%m"),
        "typical": X[TYPICAL].median().round(2).to_dict(),
        "parishes": parish_summary(listings),
        "test_mae": scores["mae_eur"],
        "test_median_ape": scores["median_ape"],
        "test_coverage": coverage.loc["Com calibração", "coverage"],
    }
    text = json.dumps(meta, indent=2, ensure_ascii=False)
    (APP_DATA_DIR / "meta.json").write_text(text + "\n", encoding="utf-8", newline="\n")

    # Simplified to about 10 m, which is invisible on the map and much smaller to send.
    parishes = gpd.read_file(PROCESSED_DIR / "freguesias.geojson").to_crs(3763)
    parishes["geometry"] = parishes.simplify_coverage(10)
    parishes.to_crs(4326).to_file(
        APP_DATA_DIR / "freguesias.geojson", driver="GeoJSON", COORDINATE_PRECISION=5
    )
    print(f"Margin: {model.margin:.4f}")


if __name__ == "__main__":
    main()
