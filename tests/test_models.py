import numpy as np
import pandas as pd
import pytest

from lisbon_pricing.metrics import interval_metrics, pinball_loss
from lisbon_pricing.models import MedianBaseline, conformal_margin, finish_interval, make_ridge


def test_median_baseline_falls_back_when_data_is_scarce() -> None:
    X = pd.DataFrame(
        {
            "freguesia": pd.Categorical(["Arroios"] * 5 + ["Belém"]),
            "room_type": pd.Categorical(["Entire home/apt"] * 6),
        }
    )
    y = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 100.0])

    predicted = MedianBaseline().fit(X, y).predict(X)

    assert predicted[0] == 3.0  # median of Arroios
    assert predicted[5] == 3.5  # Belém has one listing: median of the room type


def test_ridge_handles_missing_values_and_new_categories() -> None:
    train = pd.DataFrame({"size": [1.0, 2.0, None], "area": pd.Categorical(["a", "b", "a"])})
    new = pd.DataFrame({"size": [None], "area": pd.Categorical(["never seen"])})

    predicted = make_ridge().fit(train, pd.Series([1.0, 2.0, 1.5])).predict(new)

    assert np.isfinite(predicted).all()


def test_conformal_margin_fixes_a_narrow_interval() -> None:
    rng = np.random.default_rng(0)
    y = pd.Series(rng.normal(0, 1, 5000))
    # The right 10-90 interval of a standard normal ends at 1.28; these are too narrow.
    raw = pd.DataFrame({"low": -0.5, "mid": 0.0, "high": 0.5}, index=y.index)

    margin = conformal_margin(y, raw)

    assert margin == pytest.approx(0.78, abs=0.05)
    assert interval_metrics(y, finish_interval(raw, margin))["coverage"] == pytest.approx(
        0.80, abs=0.001
    )


def test_interval_is_always_ordered() -> None:
    crossed = pd.DataFrame({"low": [5.0], "mid": [4.0], "high": [3.0]})

    result = finish_interval(crossed, margin=0.1).iloc[0]

    assert result["low"] <= result["mid"] <= result["high"]


def test_pinball_loss_punishes_the_right_side() -> None:
    y = pd.Series([10.0])

    assert pinball_loss(y, np.array([8.0]), 0.9) == pytest.approx(1.8)  # predicted too low
    assert pinball_loss(y, np.array([12.0]), 0.9) == pytest.approx(0.2)  # predicted too high
