"""Out-of-fold predictions, shared by every comparison in the project."""

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from lisbon_pricing.neighbours import NeighbourPrice
from lisbon_pricing.splits import Split


def out_of_fold(
    make_model: Callable[[], Any],
    X: pd.DataFrame,
    y: pd.Series,
    folds: list[Split],
    neighbours_from: pd.DataFrame | None = None,
) -> np.ndarray:
    """Predict each listing with a model that did not see it.

    Pass the listings in `neighbours_from` to add the neighbour price, computed again inside
    each fold from its training prices only.
    """
    predicted = np.full(len(X), np.nan)
    for train, test in folds:
        X_train, X_test = X.iloc[train], X.iloc[test]
        if neighbours_from is not None:
            known, new = neighbours_from.iloc[train], neighbours_from.iloc[test]
            encoder = NeighbourPrice()
            X_train = X_train.assign(
                neighbour_price=encoder.fit_transform_oof(known, y.iloc[train], known["host_group"])
            )
            X_test = X_test.assign(neighbour_price=encoder.transform(new))
        predicted[test] = make_model().fit(X_train, y.iloc[train]).predict(X_test)
    return predicted
