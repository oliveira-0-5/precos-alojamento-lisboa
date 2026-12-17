"""Turn the raw price into a comparable nightly price and filter unusable listings."""

import json

import pandas as pd

from lisbon_pricing.config import MUNICIPALITY

# From 28 nights on, Airbnb switches to monthly pricing, which is a different market.
MAX_STAY_NIGHTS = 27
# A listing with no review in the last year gives no evidence that anyone pays its price.
MAX_DAYS_SINCE_REVIEW = 365
# Prices per guest above this are placeholders used to block bookings (see the EDA notebook).
MAX_PRICE_PER_GUEST = 1000.0
MIN_PRICE = 10.0

# The source files lost every accented letter in the parish names.
PARISH_NAMES = {
    "Alcntara": "Alcântara",
    "Belm": "Belém",
    "Misericrdia": "Misericórdia",
    "Parque das Naes": "Parque das Nações",
    "Penha de Frana": "Penha de França",
    "Santo Antnio": "Santo António",
    "So Domingos de Benfica": "São Domingos de Benfica",
    "So Vicente": "São Vicente",
}


def parse_price(price: pd.Series) -> pd.Series:
    """Convert text such as "$1,234.50" to a number. The "$" is cosmetic: values are in EUR."""
    return pd.to_numeric(price.str.replace(r"[$€,\s]", "", regex=True))


def quote_extras(raw_quote: object) -> float:
    """Return the taxes and cleaning fee that a quote lists separately, in EUR."""
    if not isinstance(raw_quote, str):
        return 0.0
    quote = json.loads(raw_quote)["quote"]
    return float(quote["taxes"] or 0) + float(quote["cleaning_fee"] or 0)


def add_nightly_price(listings: pd.DataFrame) -> pd.DataFrame:
    """Add the target (`price_night`) and the stay it was quoted for.

    Only some quotes include taxes, so they are removed to make prices comparable.
    """
    checkin = listings["price_quote_checkin_date"]
    nights = (listings["price_quote_checkout_date"] - checkin).dt.days
    extras = listings["price_quote_raw"].map(quote_extras)
    return listings.assign(
        quote_nights=nights,
        quote_checkin=checkin,
        quote_lead_days=(checkin - listings["last_scraped"]).dt.days,
        price_night=parse_price(listings["price"]) - extras / nights,
    )


def clean(listings: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply the filters in order. Returns the clean listings and the rows left at each step."""
    df = add_nightly_price(listings)
    days_since_review = (df["last_scraped"] - df["last_review"]).dt.days

    # Comparisons with missing values are False, so listings without the value are removed.
    filters = {
        "No concelho de Lisboa": df["neighbourhood_group_cleansed"] == MUNICIPALITY,
        "Com cotação de preço completa": df["price_quote_total_price"].notna(),
        "Encontrado nesta recolha": df["source"] != "previous scrape",
        "Cotação até 27 noites": df["quote_nights"] <= MAX_STAY_NIGHTS,
        "Com review nos últimos 12 meses": days_since_review <= MAX_DAYS_SINCE_REVIEW,
        "Preço plausível": (df["price_night"] >= MIN_PRICE)
        & (df["price_night"] / df["accommodates"] <= MAX_PRICE_PER_GUEST),
    }
    keep = pd.Series(True, index=df.index)
    steps = [("Ficheiro original", len(df))]
    for name, mask in filters.items():
        keep &= mask
        steps.append((name, int(keep.sum())))

    funnel = pd.DataFrame(steps, columns=["filtro", "anuncios"])
    funnel["removidos"] = -funnel["anuncios"].diff().fillna(0).astype(int)

    # These columns hold the price itself or were only needed for filtering.
    used = [
        "price",
        "price_quote_total_price",
        "price_quote_raw",
        "price_quote_checkin_date",
        "price_quote_checkout_date",
        "source",
        "neighbourhood_group_cleansed",
    ]
    cleaned = df[keep].drop(columns=used).rename(columns={"neighbourhood_cleansed": "freguesia"})
    cleaned["freguesia"] = cleaned["freguesia"].replace(PARISH_NAMES)
    return cleaned.reset_index(drop=True), funnel
