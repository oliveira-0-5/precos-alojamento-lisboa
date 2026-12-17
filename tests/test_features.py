import json

import pandas as pd
import pytest

from lisbon_pricing.config import CITY_CENTRE
from lisbon_pricing.features import (
    CATEGORICAL,
    NUMERIC,
    amenity_flags,
    build_features,
    distance_km,
    group_property,
    parse_bathrooms,
    weekend_share,
)


def make_listings() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "latitude": [38.7077, 38.7685],
            "longitude": [-9.1366, -9.0940],
            "freguesia": ["Santa Maria Maior", "Parque das Nações"],
            "room_type": ["Entire home/apt", "Private room"],
            "property_type": ["Entire rental unit", "Room in hotel"],
            "bathrooms_text": ["1.5 baths", "1 shared bath"],
            "accommodates": [4, 2],
            "bedrooms": [2.0, 1.0],
            "beds": [2.0, None],
            "minimum_nights": [2.0, 1.0],
            "amenities": ['["Wifi", "Elevator"]', "[]"],
            "number_of_reviews": [10, 5],
            "number_of_reviews_ltm": [3, 1],
            "review_scores_rating": [4.8, 4.5],
            "review_scores_cleanliness": [4.8, 4.5],
            "review_scores_location": [4.8, 4.5],
            "calculated_host_listings_count": [1, 12],
            "hosts_time_as_host_years": [3, 8],
            "host_is_superhost": ["t", "f"],
            "quote_checkin": pd.to_datetime(["2026-10-02", "2026-10-05"]),
            "quote_nights": [2.0, 1.0],
            "quote_lead_days": [10, 13],
            "price_night": [150.0, 90.0],
        }
    )


def test_distance_to_known_places() -> None:
    latitude, longitude = pd.Series([38.7077, 41.1496]), pd.Series([-9.1366, -8.6109])

    distances = distance_km(latitude, longitude, CITY_CENTRE)

    assert distances[0] == pytest.approx(0.0, abs=1e-6)
    assert distances[1] == pytest.approx(275, abs=2)  # Porto, in a straight line


def test_parse_bathrooms() -> None:
    parsed = parse_bathrooms(pd.Series(["1.5 shared baths", "Shared half-bath", "2 baths", None]))

    assert parsed[:3].tolist() == [1.5, 0.5, 2.0]
    assert pd.isna(parsed[3])


@pytest.mark.parametrize(
    ("property_type", "group"),
    [
        ("Entire rental unit", "apartment"),
        ("Room in aparthotel", "hotel"),
        ("Private room in hostel", "guesthouse"),
        ("Entire townhouse", "house"),
        ("Houseboat", "unusual"),
        ("Tiny home", "unusual"),
        ("Entire serviced apartment", "serviced"),
        ("Holiday park", "other"),
    ],
)
def test_group_property(property_type: str, group: str) -> None:
    assert group_property(property_type) == group


@pytest.mark.parametrize(
    ("amenity", "flag", "expected"),
    [
        ("Shared outdoor pool - available all year", "has_pool", 1),
        ("Private hot tub", "has_pool", 1),
        ("Whirlpool refrigerator", "has_pool", 0),
        ("Pool table", "has_pool", 0),
        ("AC - split type ductless system", "has_ac", 1),
        ("Dishwasher", "has_washer", 0),
        ("Free washer – In unit", "has_washer", 1),
        ("40 inch HDTV with standard cable", "has_tv", 1),
        ("Free parking garage on premises – 1 space", "has_parking_on_site", 1),
        ("Paid parking off premises", "has_parking_on_site", 0),
        ("Breakfast bar", "has_breakfast", 0),
    ],
)
def test_amenity_flags(amenity: str, flag: str, expected: int) -> None:
    flags = amenity_flags(pd.Series([json.dumps([amenity, "Wifi"])]))

    assert flags.loc[0, flag] == expected
    assert flags.loc[0, "amenity_count"] == 2


def test_weekend_share() -> None:
    checkin = pd.Series(pd.to_datetime(["2026-10-02", "2026-10-04", "2026-10-03"]))  # Fri Sun Sat

    assert weekend_share(checkin, pd.Series([2, 2, 2])).tolist() == [1.0, 0.0, 0.5]


def test_build_features_never_uses_the_price() -> None:
    listings = make_listings()

    features = build_features(listings)

    assert list(features.columns) == NUMERIC + CATEGORICAL
    assert not [column for column in features if "price" in column]
    pd.testing.assert_frame_equal(features, build_features(listings.assign(price_night=1.0)))
