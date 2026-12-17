import numpy as np
import pandas as pd

from lisbon_pricing.neighbours import NeighbourPrice


def make_city(n: int = 200) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Random listings where the east of the city is more expensive. Each host has two."""
    rng = np.random.default_rng(0)
    listings = pd.DataFrame(
        {
            "latitude": rng.uniform(38.70, 38.78, n),
            "longitude": rng.uniform(-9.20, -9.10, n),
            "room_type": rng.choice(["Entire home/apt", "Private room"], n),
            "accommodates": rng.integers(1, 7, n),
        }
    )
    east = (listings["longitude"] > -9.15).astype(float)
    log_price = 4 + 0.5 * np.log(listings["accommodates"]) + 0.4 * east + rng.normal(0, 0.05, n)
    return listings, log_price, pd.Series(np.arange(n) // 2)


def test_own_and_same_host_prices_never_reach_the_feature() -> None:
    listings, log_price, hosts = make_city()
    before = NeighbourPrice(k=5).fit_transform_oof(listings, log_price, hosts)

    changed = log_price.copy()
    changed[hosts == 3] += 10  # both listings of host 3 become absurdly expensive
    after = NeighbourPrice(k=5).fit_transform_oof(listings, changed, hosts)

    same_fold_hidden = hosts == 3
    np.testing.assert_allclose(after[same_fold_hidden], before[same_fold_hidden])
    assert not np.allclose(after, before)  # other listings do see host 3


def test_expensive_area_gets_a_higher_value() -> None:
    listings, log_price, _ = make_city()
    places = pd.DataFrame({"latitude": [38.74, 38.74], "longitude": [-9.11, -9.19]})

    east, west = NeighbourPrice(k=10).fit(listings, log_price).transform(places)

    assert 0.3 < east - west < 0.5


def test_unseen_room_type_does_not_fail() -> None:
    listings, log_price, _ = make_city()
    listings.loc[0, "room_type"] = "Shared room"  # a single listing: no line can be fitted

    values = NeighbourPrice(k=5).fit(listings, log_price).transform(listings)

    assert values.notna().all()
