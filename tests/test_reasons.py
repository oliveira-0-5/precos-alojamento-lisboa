import numpy as np
import pandas as pd
import pytest

from lisbon_pricing.features import AMENITY_PATTERNS, MODEL_FEATURES
from lisbon_pricing.reasons import AMENITY_LABELS, GROUPS, describe, group_shap, top_reasons


class FakeModel:
    """Returns fixed SHAP values: +0.2 for capacity, -0.5 for longitude, 0.01 elsewhere."""

    def predict(self, X: pd.DataFrame, pred_contrib: bool) -> np.ndarray:
        values = pd.DataFrame(0.0, index=X.index, columns=[*X.columns, "base"])
        values["accommodates"], values["longitude"], values["base"] = 0.2, -0.5, 5.0
        return values.to_numpy()


@pytest.fixture
def listing() -> pd.DataFrame:
    row = dict.fromkeys(MODEL_FEATURES, 1.0)
    row |= {"distance_centre_km": 2.34, "accommodates": 4, "bedrooms": 0, "bathrooms": 1.5}
    row |= {"room_type": "Private room", "property_group": "apartment", "has_pool": 0}
    return pd.DataFrame([row])


def test_every_model_feature_is_explained_exactly_once() -> None:
    grouped = [feature for features in GROUPS.values() for feature in features]

    assert sorted([*grouped, *AMENITY_PATTERNS]) == sorted(MODEL_FEATURES)
    assert set(AMENITY_LABELS) == set(AMENITY_PATTERNS)


def test_grouping_keeps_the_total() -> None:
    values = pd.DataFrame([np.arange(len(MODEL_FEATURES), dtype=float)], columns=MODEL_FEATURES)

    assert group_shap(values).sum(axis=1)[0] == pytest.approx(values.sum(axis=1)[0])


def test_top_reasons_are_sorted_by_strength(listing: pd.DataFrame) -> None:
    reasons = top_reasons(FakeModel(), listing, count=2)

    assert reasons["reason"][0] == "Localização (a 2,3 km da Praça do Comércio)"
    assert reasons["effect"][0] == pytest.approx(np.exp(-0.5) - 1)
    assert reasons["reason"][1] == "Dimensão (4 hóspedes, estúdio, 1,5 casas de banho)"


def test_describe_amenities(listing: pd.DataFrame) -> None:
    row = listing.iloc[0]

    assert describe("has_ac", row) == "Tem ar condicionado"
    assert describe("has_pool", row) == "Não indica piscina ou jacúzi"
    assert describe("Tipo de alojamento", row) == "Tipo de alojamento (quarto privado)"
