"""Error metrics, always computed from log prices."""

import numpy as np
import pandas as pd


def price_metrics(log_true: pd.Series, log_predicted: np.ndarray) -> dict[str, float]:
    """Mean absolute error in EUR, median error in %, and R² of the log price."""
    true, predicted = np.exp(log_true), np.exp(log_predicted)
    error = (predicted - true).abs()
    residual = ((log_true - log_predicted) ** 2).sum()
    total = ((log_true - log_true.mean()) ** 2).sum()
    return {
        "mae_eur": float(error.mean()),
        "median_ape": float((error / true).median()),
        "r2_log": float(1 - residual / total),
    }
