import pandas as pd
import pytest

from lisbon_pricing.config import CITY_CENTRE
from lisbon_pricing.estimate import Estimator, Home
from lisbon_pricing.features import MODEL_FEATURES


@pytest.fixture(scope="module")
def estimator() -> Estimator:
    return Estimator()


def test_find_parish(estimator: Estimator) -> None:
    assert estimator.find_parish(*CITY_CENTRE) == "Santa Maria Maior"
    assert estimator.find_parish(38.6970, -9.4220) is None  # Cascais


def test_features_match_the_training_columns(estimator: Estimator) -> None:
    features = estimator.to_features(Home(*CITY_CENTRE, amenities=["has_ac"]))

    assert list(features.columns) == MODEL_FEATURES
    assert features.loc[0, "has_ac"] == 1
    assert features.loc[0, "has_pool"] == 0
    assert features.loc[0, "distance_centre_km"] == pytest.approx(0, abs=1e-6)


def test_estimates_are_ordered_and_plausible(estimator: Estimator) -> None:
    small = estimator.estimate(Home(*CITY_CENTRE, accommodates=2, bedrooms=0, beds=1))
    large = estimator.estimate(Home(*CITY_CENTRE, accommodates=10, bedrooms=5, beds=6))

    for result in (small, large):
        assert 10 < result.low < result.mid < result.high < 3000
        assert len(result.reasons) == 5
    assert large.mid > 1.5 * small.mid


def test_every_parish_on_the_map_has_statistics(estimator: Estimator) -> None:
    names = {area["properties"]["freguesia"] for area in estimator.geojson["features"]}

    assert names == set(estimator.meta["parishes"])
    assert len(names) == 24


def test_app_data_has_only_aggregates(estimator: Estimator) -> None:
    assert pd.DataFrame(estimator.meta["parishes"]).loc["listings"].min() >= 10
    assert "host" not in str(estimator.meta)
