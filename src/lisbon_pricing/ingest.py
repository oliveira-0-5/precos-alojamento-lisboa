"""Read a raw snapshot and drop personal data before anything else touches it."""

from pathlib import Path

import numpy as np
import pandas as pd

from lisbon_pricing.config import SEED

# Allowlist instead of a list of columns to remove: if Inside Airbnb adds a new column with
# personal data, it stays out by default. Deliberately left out: host names, photos, "about"
# texts and profile URLs, the listing title and description (they often contain names), and
# the licence number (it can be looked up in the public registry, which names the owner).
KEEP_COLUMNS = [
    "id",
    "last_scraped",
    "source",
    "neighbourhood_cleansed",
    "neighbourhood_group_cleansed",
    "latitude",
    "longitude",
    "property_type",
    "room_type",
    "accommodates",
    "bathrooms_text",
    "bedrooms",
    "beds",
    "amenities",
    "minimum_nights",
    "hosts_time_as_host_years",
    "host_is_superhost",
    "calculated_host_listings_count",
    "number_of_reviews",
    "number_of_reviews_ltm",
    "last_review",
    "reviews_per_month",
    "review_scores_rating",
    "review_scores_cleanliness",
    "review_scores_location",
    "price",
    "price_quote_checkin_date",
    "price_quote_checkout_date",
    "price_quote_total_price",
    "price_quote_raw",
]


def anonymise_hosts(host_id: pd.Series, seed: int = SEED) -> pd.Series:
    """Replace host ids with shuffled integers.

    Listings of the same host still share a number, which is all the train/test split needs.
    """
    codes, hosts = pd.factorize(host_id)
    shuffled = np.random.default_rng(seed).permutation(len(hosts))
    return pd.Series(shuffled[codes], index=host_id.index, name="host_group")


def read_snapshot(folder: Path) -> pd.DataFrame:
    """Load `listings.csv.gz` from a snapshot folder, without personal data."""
    raw = pd.read_csv(
        folder / "listings.csv.gz",
        usecols=[*KEEP_COLUMNS, "host_id"],
        parse_dates=[
            "last_scraped",
            "last_review",
            "price_quote_checkin_date",
            "price_quote_checkout_date",
        ],
    )
    return raw[KEEP_COLUMNS].assign(host_group=anonymise_hosts(raw["host_id"]))
