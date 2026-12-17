"""Explain a prediction in Portuguese from its SHAP values.

SHAP splits the prediction (in log price) into one contribution per feature. Related features
are added up, because "location" means more to a person than latitude and longitude apart.
In log price a sum becomes a product in euros, so each contribution reads as a percentage.
"""

from typing import Any

import numpy as np
import pandas as pd

from lisbon_pricing.features import AMENITY_PATTERNS, MODEL_FEATURES

GROUPS = {
    "Localização": ["latitude", "longitude", "distance_centre_km"],
    "Dimensão": ["accommodates", "bedrooms", "beds", "bathrooms"],
    "Tipo de alojamento": ["room_type", "property_group", "shared_bathroom"],
    "Reviews": [
        "number_of_reviews",
        "number_of_reviews_ltm",
        "review_scores_rating",
        "review_scores_cleanliness",
        "review_scores_location",
    ],
    "Estadia": ["quote_nights", "quote_weekend_share", "quote_lead_days", "minimum_nights"],
    "Total de comodidades": ["amenity_count"],
}

AMENITY_LABELS = {
    "has_ac": "ar condicionado",
    "has_heating": "aquecimento",
    "has_elevator": "elevador",
    "has_balcony": "varanda ou pátio",
    "has_water_view": "vista para o rio ou mar",
    "has_city_view": "vista para a cidade",
    "has_parking_on_site": "estacionamento no local",
    "has_pool": "piscina ou jacúzi",
    "has_washer": "máquina de lavar roupa",
    "has_dishwasher": "máquina de lavar loiça",
    "has_tv": "televisão",
    "has_workspace": "espaço de trabalho",
    "has_crib": "berço",
    "has_breakfast": "pequeno-almoço",
    "allows_pets": "aceita animais",
}

ROOM_LABELS = {
    "Entire home/apt": "casa inteira",
    "Private room": "quarto privado",
    "Shared room": "quarto partilhado",
    "Hotel room": "quarto de hotel",
}


def shap_values(model: Any, X: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Contribution of each feature, and the base value that they are added to.

    LightGBM computes exact SHAP values for trees itself, so the app does not need `shap`.
    """
    values = np.asarray(model.predict(X, pred_contrib=True))
    return pd.DataFrame(values[:, :-1], index=X.index, columns=X.columns), float(values[0, -1])


def group_shap(values: pd.DataFrame) -> pd.DataFrame:
    """Add up the contributions of related features. Each amenity stays on its own."""
    groups = {name: values[features].sum(axis=1) for name, features in GROUPS.items()}
    return pd.DataFrame(groups | {name: values[name] for name in AMENITY_PATTERNS})


def _plural(count: float, singular: str, plural: str) -> str:
    number = f"{count:g}".replace(".", ",")
    return f"{number} {singular if count == 1 else plural}"


def describe(group: str, row: pd.Series) -> str:
    """Name a group using the values of the listing, such as "Dimensão (4 hóspedes, …)"."""
    if group in AMENITY_LABELS:
        label = AMENITY_LABELS[group]
        if group == "allows_pets":
            return "Aceita animais" if row[group] else "Não aceita animais"
        return f"{'Tem' if row[group] else 'Não indica'} {label}"
    if group == "Localização":
        distance = f"{row['distance_centre_km']:.1f}".replace(".", ",")
        return f"Localização (a {distance} km da Praça do Comércio)"
    if group == "Dimensão":
        parts = [_plural(row["accommodates"], "hóspede", "hóspedes")]
        if pd.notna(row["bedrooms"]):
            rooms = _plural(row["bedrooms"], "quarto", "quartos")
            parts.append("estúdio" if row["bedrooms"] == 0 else rooms)
        if pd.notna(row["bathrooms"]):
            parts.append(_plural(row["bathrooms"], "casa de banho", "casas de banho"))
        return f"Dimensão ({', '.join(parts)})"
    if group == "Tipo de alojamento":
        return f"Tipo de alojamento ({ROOM_LABELS[str(row['room_type'])]})"
    if group == "Reviews":
        rating = f"{row['review_scores_rating']:.2f}".replace(".", ",")
        reviews = _plural(row["number_of_reviews"], "review", "reviews")
        return f"Reputação ({rating} em 5, {reviews})"
    if group == "Estadia":
        return f"Condições da estadia ({_plural(row['quote_nights'], 'noite', 'noites')})"
    return f"Comodidades indicadas no total ({row['amenity_count']:.0f})"


def top_reasons(model: Any, listing: pd.DataFrame, count: int = 5) -> pd.DataFrame:
    """The strongest reasons behind the price of one listing, with their effect in %."""
    values, _ = shap_values(model, listing[MODEL_FEATURES])
    effects = group_shap(values).iloc[0]
    strongest = effects.reindex(effects.abs().sort_values(ascending=False).index)[:count]
    return pd.DataFrame(
        {
            "reason": [describe(group, listing.iloc[0]) for group in strongest.index],
            "effect": np.exp(strongest.to_numpy()) - 1,
        }
    )
