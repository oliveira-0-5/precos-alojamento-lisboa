import numpy as np
import pandas as pd
import pytest

from lisbon_pricing.splits import (
    drop_shared_hosts,
    grid_cells,
    host_folds,
    spatial_folds,
    split_test,
    to_metres,
)


@pytest.fixture
def city() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 600
    longitude = rng.uniform(-9.20, -9.10, n)
    return pd.DataFrame(
        {
            "latitude": rng.uniform(38.70, 38.78, n),
            "longitude": longitude,
            "freguesia": np.where(longitude > -9.15, "Este", "Oeste"),
            "host_group": rng.integers(0, 300, n),
        }
    )


def test_to_metres_matches_known_distance() -> None:
    # 0.01 degrees of latitude is about 1112 m anywhere on Earth.
    points = pd.DataFrame({"latitude": [38.71, 38.72], "longitude": [-9.14, -9.14]})

    a, b = to_metres(points)

    assert np.linalg.norm(a - b) == pytest.approx(1112, abs=1)


def test_grid_cells_group_close_listings_only() -> None:
    # About 10 m apart, then about 1.1 km away.
    points = pd.DataFrame({"latitude": [38.7101, 38.7102, 38.7201], "longitude": [-9.14] * 3})

    cells = grid_cells(points, size_m=500)

    assert cells[0] == cells[1] != cells[2]


def test_drop_shared_hosts() -> None:
    hosts = pd.Series([1, 2, 1, 3])

    kept = drop_shared_hosts(np.array([0, 1, 3]), np.array([2]), hosts)

    assert kept.tolist() == [1, 3]


def test_spatial_folds_share_no_cell_and_no_host(city: pd.DataFrame) -> None:
    cells, hosts = grid_cells(city), city["host_group"]

    folds = spatial_folds(city)

    for train, test in folds:
        assert len(train) > 0
        assert not set(cells.iloc[train]) & set(cells.iloc[test])
        assert not set(hosts.iloc[train]) & set(hosts.iloc[test])
    tested = np.concatenate([test for _, test in folds])
    assert sorted(tested) == list(range(len(city)))  # each listing is tested exactly once


def test_host_folds_share_no_host(city: pd.DataFrame) -> None:
    for train, test in host_folds(city):
        assert not set(city["host_group"].iloc[train]) & set(city["host_group"].iloc[test])


def test_split_test_is_reproducible(city: pd.DataFrame) -> None:
    first, second = split_test(city), split_test(city)

    np.testing.assert_array_equal(first[0], second[0])
    np.testing.assert_array_equal(first[1], second[1])
    assert 0.15 < len(first[1]) / len(city) < 0.25
