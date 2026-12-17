"""Error metrics, always computed from log prices."""

import numpy as np
import pandas as pd


def pinball_loss(log_true: pd.Series, log_predicted: np.ndarray, quantile: float) -> float:
    """Loss minimised by the given quantile. Lower is better."""
    gap = log_true - log_predicted
    return float(np.maximum(quantile * gap, (quantile - 1) * gap).mean())


def interval_metrics(log_true: pd.Series, interval: pd.DataFrame) -> dict[str, float]:
    """Share of real prices inside the interval, and the typical width of the interval."""
    inside = (log_true >= interval["low"]) & (log_true <= interval["high"])
    return {
        "coverage": float(inside.mean()),
        "below": float((log_true < interval["low"]).mean()),
        "above": float((log_true > interval["high"]).mean()),
        "median_width_eur": float((np.exp(interval["high"]) - np.exp(interval["low"])).median()),
    }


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
