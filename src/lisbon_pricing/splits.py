"""Train/validation/test splits. All functions return row positions, to use with `.iloc`."""

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold

from lisbon_pricing.config import CITY_CENTRE, SEED
from lisbon_pricing.features import EARTH_RADIUS_KM

Split = tuple[np.ndarray, np.ndarray]

# 1 km cells would be more independent, but a single one holds 18% of the listings.
CELL_SIZE_M = 500


def to_metres(listings: pd.DataFrame) -> np.ndarray:
    """Project to x, y metres around the centre. Treating the city as flat is accurate enough."""
    metres_per_radian = EARTH_RADIUS_KM * 1000
    centre_lat, centre_lon = np.radians(CITY_CENTRE)
    x = (np.radians(listings["longitude"]) - centre_lon) * np.cos(centre_lat) * metres_per_radian
    y = (np.radians(listings["latitude"]) - centre_lat) * metres_per_radian
    return np.column_stack([x, y])


def grid_cells(listings: pd.DataFrame, size_m: int = CELL_SIZE_M) -> pd.Series:
    """Name of the square cell where each listing is."""
    cells = np.floor(to_metres(listings) / size_m).astype(int)
    return pd.Series([f"{x}_{y}" for x, y in cells], index=listings.index)


def drop_shared_hosts(train: np.ndarray, test: np.ndarray, hosts: pd.Series) -> np.ndarray:
    """Remove from train the hosts that also appear in test."""
    values = hosts.to_numpy()
    return train[~np.isin(values[train], values[test])]


def random_folds(listings: pd.DataFrame, n_splits: int = 5) -> list[Split]:
    """Ordinary cross-validation. Optimistic here: kept only for comparison."""
    return list(KFold(n_splits, shuffle=True, random_state=SEED).split(listings))


def host_folds(listings: pd.DataFrame, n_splits: int = 5) -> list[Split]:
    """Each host is either in train or in validation."""
    folds = GroupKFold(n_splits, shuffle=True, random_state=SEED)
    return list(folds.split(listings, groups=listings["host_group"]))


def spatial_folds(
    listings: pd.DataFrame, n_splits: int = 5, separate_hosts: bool = True
) -> list[Split]:
    """Whole grid cells go to one side, with a similar mix of parishes in every fold.

    Hosts with listings in several cells would still link both sides, so by default their
    training listings are removed.
    """
    folds = StratifiedGroupKFold(n_splits, shuffle=True, random_state=SEED)
    splits = folds.split(listings, y=listings["freguesia"], groups=grid_cells(listings))
    if not separate_hosts:
        return list(splits)
    hosts = listings["host_group"]
    return [(drop_shared_hosts(train, test, hosts), test) for train, test in splits]


def split_test(listings: pd.DataFrame) -> Split:
    """Development and test sets (about 20%), with no cell or host in common.

    The test set is only for the final evaluation. Every choice is made on the first one.
    """
    return spatial_folds(listings, n_splits=5)[0]
