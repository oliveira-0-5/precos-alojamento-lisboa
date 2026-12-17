"""Price level of nearby listings. Uses prices, so it must be computed out-of-fold."""

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import BallTree

from lisbon_pricing.config import SEED


class NeighbourPrice:
    """How expensive an area is, after discounting the type and size of its listings.

    The value is the mean gap (in log price) between the k nearest known listings and the
    typical listing of the same room type and capacity. 0.10 means about 10% above typical.

    - `transform` is for new listings: it looks up the listings given to `fit`.
    - `fit_transform_oof` is for the training listings themselves: each one only sees
      listings from other folds. Folds keep each host together, so a listing never sees its
      own price nor the (often identical) prices of the same host.
    """

    def __init__(self, k: int = 20) -> None:
        self.k = k

    def fit(self, listings: pd.DataFrame, log_price: pd.Series) -> "NeighbourPrice":
        # Capacity explains most of the price, so a line per room type is enough here.
        self.overall_ = float(log_price.median())
        frame = pd.DataFrame({"type": listings["room_type"], "y": log_price})
        frame["size"] = np.log(listings["accommodates"])
        self.lines_ = {
            room: np.polyfit(rows["size"], rows["y"], deg=1)
            for room, rows in frame.groupby("type", observed=True)
            if rows["size"].nunique() > 1
        }
        self.gap_ = (log_price - self._typical(listings)).to_numpy()
        self.tree_ = BallTree(self._radians(listings), metric="haversine")
        return self

    def transform(self, listings: pd.DataFrame) -> pd.Series:
        k = min(self.k, len(self.gap_))
        nearest = self.tree_.query(self._radians(listings), k=k, return_distance=False)
        return pd.Series(self.gap_[nearest].mean(axis=1), index=listings.index)

    def fit_transform_oof(
        self, listings: pd.DataFrame, log_price: pd.Series, groups: pd.Series, folds: int = 5
    ) -> pd.Series:
        """Return out-of-fold values for training, then fit on everything for later use."""
        values = pd.Series(np.nan, index=listings.index)
        splitter = GroupKFold(n_splits=folds, shuffle=True, random_state=SEED)
        for known, hidden in splitter.split(listings, groups=groups):
            fold = NeighbourPrice(self.k).fit(listings.iloc[known], log_price.iloc[known])
            values.iloc[hidden] = fold.transform(listings.iloc[hidden])
        self.fit(listings, log_price)
        return values

    def _typical(self, listings: pd.DataFrame) -> pd.Series:
        """Typical log price for the room type and capacity."""
        typical = pd.Series(self.overall_, index=listings.index)
        for room, line in self.lines_.items():
            rows = listings["room_type"] == room
            typical[rows] = np.polyval(line, np.log(listings.loc[rows, "accommodates"]))
        return typical

    @staticmethod
    def _radians(listings: pd.DataFrame) -> np.ndarray:
        return np.radians(listings[["latitude", "longitude"]].to_numpy())
