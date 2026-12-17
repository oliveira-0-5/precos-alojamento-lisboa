import json

import pandas as pd
import pytest

from lisbon_pricing.cleaning import clean, parse_price, quote_extras


def make_listing(**changes: object) -> dict[str, object]:
    """A valid listing: 2 nights at 100 EUR each, with no taxes listed."""
    listing = {
        "neighbourhood_cleansed": "Arroios",
        "neighbourhood_group_cleansed": "Lisboa",
        "source": None,
        "last_scraped": pd.Timestamp("2026-09-20"),
        "last_review": pd.Timestamp("2026-09-01"),
        "accommodates": 2,
        "price": "$100.00",
        "price_quote_checkin_date": pd.Timestamp("2026-10-01"),
        "price_quote_checkout_date": pd.Timestamp("2026-10-03"),
        "price_quote_total_price": 200.0,
        "price_quote_raw": json.dumps({"quote": {"taxes": None, "cleaning_fee": None}}),
    }
    return listing | changes


def test_parse_price() -> None:
    parsed = parse_price(pd.Series(["$1,234.50", "$80.00", None]))

    assert parsed[0] == 1234.5
    assert parsed[1] == 80.0
    assert pd.isna(parsed[2])


def test_quote_extras_handles_missing_parts() -> None:
    assert quote_extras(json.dumps({"quote": {"taxes": "8.00", "cleaning_fee": "20"}})) == 28.0
    assert quote_extras(json.dumps({"quote": {"taxes": None, "cleaning_fee": None}})) == 0.0
    assert quote_extras(float("nan")) == 0.0


def test_taxes_are_removed_from_the_nightly_price() -> None:
    quote = json.dumps({"quote": {"taxes": "8.00", "cleaning_fee": None}})
    with_tax = make_listing(price="$104.00", price_quote_total_price=208.0, price_quote_raw=quote)

    cleaned, _ = clean(pd.DataFrame([make_listing(), with_tax]))

    assert cleaned["price_night"].tolist() == [100.0, 100.0]
    assert cleaned["quote_nights"].tolist() == [2, 2]
    assert cleaned["quote_lead_days"].tolist() == [11, 11]


@pytest.mark.parametrize(
    "changes",
    [
        {"neighbourhood_group_cleansed": "Cascais"},
        {"price_quote_total_price": None},
        {"source": "previous scrape"},
        {"price_quote_checkout_date": pd.Timestamp("2026-10-29")},
        {"last_review": pd.Timestamp("2025-09-01")},
        {"last_review": pd.NaT},
        {"price": "$9,000.00"},
        {"price": "$5.00"},
    ],
)
def test_each_filter_removes_the_listing(changes: dict[str, object]) -> None:
    listings = pd.DataFrame([make_listing(), make_listing(**changes)])

    cleaned, funnel = clean(listings)

    assert len(cleaned) == 1
    assert funnel["removidos"].sum() == 1


def test_parish_names_get_their_accents_back() -> None:
    cleaned, _ = clean(pd.DataFrame([make_listing(neighbourhood_cleansed="So Vicente")]))

    assert cleaned["freguesia"].tolist() == ["São Vicente"]


def test_columns_holding_the_price_are_dropped() -> None:
    cleaned, _ = clean(pd.DataFrame([make_listing()]))

    price_columns = [column for column in cleaned.columns if "price" in column]
    assert price_columns == ["price_night"]
