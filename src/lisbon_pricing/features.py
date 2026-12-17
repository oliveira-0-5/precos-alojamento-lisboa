"""Features computed from each listing alone, so they cannot leak prices between listings."""

import json
import re

import numpy as np
import pandas as pd

from lisbon_pricing.config import CITY_CENTRE

EARTH_RADIUS_KM = 6371.0

# Amenities chosen by domain knowledge and present in at least 1% of listings. They were not
# ranked by their effect on price, because that would use the test listings to pick features.
# Patterns match the start of the name: a plain search for "pool" also finds "Whirlpool" ovens.
AMENITY_PATTERNS = {
    "has_ac": r"(central |portable )?air conditioning|ac - ",
    "has_heating": r"(central |radiant )?heating",
    "has_elevator": r"elevator",
    "has_balcony": r"(private |shared )?patio or balcony",
    "has_water_view": r"(river|sea|ocean|bay|harbor|marina) view",
    "has_city_view": r"city skyline view",
    "has_parking_on_site": r"(free|paid) (residential )?(parking|garage|carport).* on premises",
    "has_pool": r"(private |shared )?(indoor |outdoor )?(pool|hot tub)(?! (view|table))",
    "has_washer": r"(free |paid )?washer",
    "has_dishwasher": r"dishwasher",
    "has_tv": r"(\d+ inch )?(hd)?tv",
    "has_workspace": r"dedicated workspace",
    "has_crib": r"(paid )?(crib|pack .n play)",
    "has_breakfast": r"breakfast(?! bar)",
    "allows_pets": r"pets allowed",
}

# First match wins, so more specific words come first.
PROPERTY_GROUPS = {
    "hotel": r"hotel",
    "guesthouse": r"hostel|guesthouse|bed and breakfast|guest suite",
    "serviced": r"serviced apartment",
    "apartment": r"rental unit|condo|loft|entire home/apt",
    "house": r"home|house|villa|cottage|bungalow|casa particular",
}
UNUSUAL = r"boat|camper|tiny|container|cave|tent|hut|castle"

NUMERIC = [
    "accommodates",
    "bedrooms",
    "beds",
    "bathrooms",
    "shared_bathroom",
    "minimum_nights",
    "amenity_count",
    "number_of_reviews",
    "number_of_reviews_ltm",
    "review_scores_rating",
    "review_scores_cleanliness",
    "review_scores_location",
    "host_listings",
    "host_years",
    "is_superhost",
    "distance_centre_km",
    "latitude",
    "longitude",
    "quote_nights",
    "quote_weekend_share",
    "quote_lead_days",
    *AMENITY_PATTERNS,
]
CATEGORICAL = ["freguesia", "room_type", "property_group"]

# Built but left out of the final model: removing them does not increase the error (see
# reports/selecao_features.csv). Coordinates already tell the model where the listing is.
NOT_USEFUL = ["freguesia", "host_listings", "host_years", "is_superhost"]
MODEL_FEATURES = [name for name in NUMERIC + CATEGORICAL if name not in NOT_USEFUL]


def distance_km(latitude: pd.Series, longitude: pd.Series, point: tuple[float, float]) -> pd.Series:
    """Great-circle (haversine) distance from each listing to a point."""
    lat, lon = np.radians(latitude), np.radians(longitude)
    point_lat, point_lon = np.radians(point)
    a = (
        np.sin((lat - point_lat) / 2) ** 2
        + np.cos(lat) * np.cos(point_lat) * np.sin((lon - point_lon) / 2) ** 2
    )
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def parse_bathrooms(text: pd.Series) -> pd.Series:
    """Read the number from texts such as "1.5 shared baths". "Half-bath" has no digits."""
    number = pd.to_numeric(text.str.extract(r"([\d.]+)")[0])
    return number.mask(text.str.contains("half-bath", case=False, na=False), 0.5)


def group_property(property_type: str) -> str:
    """Reduce over 50 property types, many with a single listing, to a few groups."""
    if re.search(UNUSUAL, property_type, re.IGNORECASE):
        return "unusual"
    for group, pattern in PROPERTY_GROUPS.items():
        if re.search(pattern, property_type, re.IGNORECASE):
            return group
    return "other"


def amenity_flags(amenities: pd.Series) -> pd.DataFrame:
    """Count the amenities and flag the relevant ones. 0 means "not mentioned in the listing"."""
    items = amenities.map(json.loads)
    flags = {"amenity_count": items.map(len)}
    for name, pattern in AMENITY_PATTERNS.items():
        matcher = re.compile(pattern, re.IGNORECASE)
        flags[name] = items.map(lambda names, m=matcher: int(any(m.match(n) for n in names)))
    return pd.DataFrame(flags, index=amenities.index)


def weekend_share(checkin: pd.Series, nights: pd.Series) -> pd.Series:
    """Share of the quoted nights that are a Friday or a Saturday."""
    shares = [
        sum((day + i) % 7 in (4, 5) for i in range(n)) / n
        for day, n in zip(checkin.dt.day_of_week, nights.astype(int), strict=True)
    ]
    return pd.Series(shares, index=checkin.index, dtype=float)


def build_features(listings: pd.DataFrame) -> pd.DataFrame:
    """Return the model inputs for clean listings. The price column is never read."""
    derived = pd.DataFrame(
        {
            "bathrooms": parse_bathrooms(listings["bathrooms_text"]),
            "shared_bathroom": listings["bathrooms_text"]
            .str.contains("shared", case=False, na=False)
            .astype(int),
            "property_group": listings["property_type"].map(group_property),
            "host_listings": listings["calculated_host_listings_count"],
            "host_years": listings["hosts_time_as_host_years"],
            "is_superhost": (listings["host_is_superhost"] == "t").astype(int),
            "distance_centre_km": distance_km(
                listings["latitude"], listings["longitude"], CITY_CENTRE
            ),
            "quote_weekend_share": weekend_share(
                listings["quote_checkin"], listings["quote_nights"]
            ),
        }
    )
    features = pd.concat([listings, derived, amenity_flags(listings["amenities"])], axis=1)
    features = features[NUMERIC + CATEGORICAL]
    return features.astype({column: "category" for column in CATEGORICAL})
