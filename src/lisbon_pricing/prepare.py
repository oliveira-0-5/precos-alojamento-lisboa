"""Build the processed data: `uv run python -m lisbon_pricing.prepare`."""

from pathlib import Path

import geopandas as gpd

from lisbon_pricing.cleaning import PARISH_NAMES, clean
from lisbon_pricing.config import MUNICIPALITY, PROCESSED_DIR, REPORTS_DIR, list_snapshots
from lisbon_pricing.ingest import read_snapshot


def read_parishes(folder: Path) -> gpd.GeoDataFrame:
    """Load the boundaries of Lisbon's parishes (freguesias)."""
    areas = gpd.read_file(folder / "neighbourhoods.geojson")
    areas = areas[areas["neighbourhood_group"] == MUNICIPALITY]
    areas = areas.rename(columns={"neighbourhood": "freguesia"})[["freguesia", "geometry"]]
    return areas.replace({"freguesia": PARISH_NAMES})


def main() -> None:
    snapshots = list_snapshots()
    if not snapshots:
        raise SystemExit("No snapshot found. Expected data/raw/YYYY-MM-DD/listings.csv.gz")

    parishes = read_parishes(snapshots[-1])
    parishes.to_file(PROCESSED_DIR / "freguesias.geojson", driver="GeoJSON")

    for folder in snapshots:
        listings, funnel = clean(read_snapshot(folder))
        unknown = set(listings["freguesia"]) - set(parishes["freguesia"])
        if unknown:
            raise ValueError(f"Parishes without boundaries: {unknown}")
        listings.to_parquet(PROCESSED_DIR / f"listings_{folder.name}.parquet", index=False)
        funnel.to_csv(REPORTS_DIR / f"limpeza_{folder.name}.csv", index=False)
        print(f"{folder.name}\n{funnel.to_string(index=False)}\n")


if __name__ == "__main__":
    main()
