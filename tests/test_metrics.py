import numpy as np
import pandas as pd
import pytest

from lisbon_pricing.metrics import price_metrics


def test_price_metrics_are_in_euros() -> None:
    log_true = pd.Series(np.log([100.0, 200.0, 50.0]))

    scores = price_metrics(log_true, np.log([110.0, 180.0, 50.0]))

    assert scores["mae_eur"] == pytest.approx(10.0)
    assert scores["median_ape"] == pytest.approx(0.10)
    assert 0 < scores["r2_log"] < 1
