"""What the app needs to estimate a price: load the exported files and build one listing."""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from shapely.geometry import Point, shape

from lisbon_pricing.config import APP_DATA_DIR, CITY_CENTRE
from lisbon_pricing.features import AMENITY_PATTERNS, MODEL_FEATURES, distance_km
from lisbon_pricing.models import QUANTILES, finish_interval
from lisbon_pricing.reasons import top_reasons


@dataclass
class Home:
    """The answers given in the calculator."""

    latitude: float
    longitude: float
    room_type: str = "Entire home/apt"
    property_group: str = "apartment"
    accommodates: int = 4
    bedrooms: int = 1
    beds: int = 2
    bathrooms: float = 1.0
    shared_bathroom: bool = False
    amenities: list[str] = field(default_factory=list)
    nights: int = 2
    weekend_share: float = 0.0
    lead_days: int = 14
    typical: dict[str, float] = field(default_factory=dict)


@dataclass
class Estimate:
    low: float
    mid: float
    high: float
    reasons: pd.DataFrame


class Estimator:
    def __init__(self, folder: Path = APP_DATA_DIR) -> None:
        self.meta: dict[str, Any] = json.loads((folder / "meta.json").read_text("utf-8"))
        self.geojson = json.loads((folder / "freguesias.geojson").read_text("utf-8"))
        self.models = {
            name: lgb.Booster(model_str=(folder / f"model_{name}.txt").read_text("utf-8"))
            for name in QUANTILES
        }
        self._areas = {
            area["properties"]["freguesia"]: shape(area["geometry"])
            for area in self.geojson["features"]
        }

    def find_parish(self, latitude: float, longitude: float) -> str | None:
        """Parish of a point, or None when it is outside the municipality."""
        point = Point(longitude, latitude)
        return next((name for name, area in self._areas.items() if area.contains(point)), None)

    def to_features(self, home: Home) -> pd.DataFrame:
        """One row with the same columns the model was trained on."""
        latitude, longitude = pd.Series([home.latitude]), pd.Series([home.longitude])
        row = {
            **self.meta["typical"],
            **home.typical,
            **{name: int(name in home.amenities) for name in AMENITY_PATTERNS},
            "latitude": home.latitude,
            "longitude": home.longitude,
            "distance_centre_km": distance_km(latitude, longitude, CITY_CENTRE)[0],
            "room_type": home.room_type,
            "property_group": home.property_group,
            "accommodates": home.accommodates,
            "bedrooms": home.bedrooms,
            "beds": home.beds,
            "bathrooms": home.bathrooms,
            "shared_bathroom": int(home.shared_bathroom),
            "quote_nights": home.nights,
            "quote_weekend_share": home.weekend_share,
            "quote_lead_days": home.lead_days,
            "minimum_nights": min(home.nights, 2),
        }
        frame = pd.DataFrame([row])[MODEL_FEATURES]
        return frame.astype({"room_type": "category", "property_group": "category"})

    def estimate(self, home: Home, reasons: int = 5) -> Estimate:
        X = self.to_features(home)
        raw = pd.DataFrame({name: model.predict(X) for name, model in self.models.items()})
        low, mid, high = np.exp(finish_interval(raw, self.meta["margin"]).iloc[0])
        return Estimate(low, mid, high, top_reasons(self.models["mid"], X, reasons))
