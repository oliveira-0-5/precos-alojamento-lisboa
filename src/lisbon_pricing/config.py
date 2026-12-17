"""Project-wide paths and constants, kept in one place so every step agrees on them."""

import re
from pathlib import Path

# config.py lives in src/lisbon_pricing/, so the project root is two folders above its own.
ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
# Everything the Streamlit app needs. Versioned, and without data of individual listings.
APP_DATA_DIR = ROOT / "app_data"

# Single seed for splits and models, so results can be reproduced.
SEED = 42

# The Inside Airbnb "Lisbon" file covers more than the city. We keep only this municipality.
MUNICIPALITY = "Lisboa"

# Praça do Comércio (latitude, longitude), used as the city centre.
CITY_CENTRE = (38.7077, -9.1366)

SNAPSHOT_NAME = re.compile(r"\d{4}-\d{2}-\d{2}")


def list_snapshots(raw_dir: Path = RAW_DIR) -> list[Path]:
    """Return the snapshot folders (named YYYY-MM-DD), oldest first.

    ISO dates sort chronologically as plain text, so no date parsing is needed.
    """
    return sorted(p for p in raw_dir.iterdir() if p.is_dir() and SNAPSHOT_NAME.fullmatch(p.name))
