"""Load the processed listings."""

import numpy as np
import pandas as pd

from lisbon_pricing.config import PROCESSED_DIR, list_snapshots
from lisbon_pricing.splits import split_test


def load_listings() -> pd.DataFrame:
    """Clean listings of the most recent snapshot."""
    return pd.read_parquet(PROCESSED_DIR / f"listings_{list_snapshots()[-1].name}.parquet")


def load_development() -> tuple[pd.DataFrame, pd.Series]:
    """Development listings and their log price. The test set stays untouched."""
    listings = load_listings()
    development, _ = split_test(listings)
    listings = listings.iloc[development].reset_index(drop=True)
    return listings, np.log(listings["price_night"])
