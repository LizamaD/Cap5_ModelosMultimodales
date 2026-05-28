#!/usr/bin/env python3
"""Build a light municipal geometry index for Sentinel-2 sampling.

The repo intentionally avoids requiring geopandas/shapely here. We read the
municipal GeoJSON zip directly and store IDs, names, bbox and rough centroids.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
GEOZIP = ROOT / "data/raw/mexico_municipios_geojson_2020_phantominsights.zip"
POVERTY = ROOT / "data/processed/coneval_pobreza_municipal_2020_tasas.parquet"
OUT_PARQUET = ROOT / "data/sentinel2/manifests/municipal_geometries_2020_index.parquet"
OUT_CSV = ROOT / "data/sentinel2/manifests/municipal_geometries_2020_index.csv"


def iter_lon_lat(geometry: dict):
    """Yield lon/lat pairs from Polygon or MultiPolygon GeoJSON geometry."""
    if geometry["type"] == "Polygon":
        polygons = [geometry["coordinates"]]
    elif geometry["type"] == "MultiPolygon":
        polygons = geometry["coordinates"]
    else:
        return

    for polygon in polygons:
        for ring in polygon:
            for lon, lat in ring:
                yield float(lon), float(lat)


def main() -> None:
    poverty = pd.read_parquet(POVERTY)
    poverty_cols = ["cvegeo", "pobreza_pct", "pobreza_extrema_pct", "poblacion"]
    poverty = poverty[poverty_cols].copy()

    rows = []
    with zipfile.ZipFile(GEOZIP) as zf:
        with zf.open("mexico.json") as f:
            geo = json.load(f)

    for feature in geo["features"]:
        props = feature["properties"]
        coords = np.array(list(iter_lon_lat(feature["geometry"])), dtype=float)
        if coords.size == 0:
            continue

        lon = coords[:, 0]
        lat = coords[:, 1]
        rows.append(
            {
                "cvegeo": props["CVEGEO"],
                "cve_ent": props["CVE_ENT"],
                "cve_mun": props["CVE_MUN"],
                "entidad": props["NOM_ENT"],
                "municipio": props["NOM_MUN"],
                "bbox_min_lon": lon.min(),
                "bbox_min_lat": lat.min(),
                "bbox_max_lon": lon.max(),
                "bbox_max_lat": lat.max(),
                "centroid_lon_bbox": (lon.min() + lon.max()) / 2,
                "centroid_lat_bbox": (lat.min() + lat.max()) / 2,
                "geojson_area_raw": props.get("Area"),
                "geojson_perimeter_raw": props.get("PERIMETER"),
            }
        )

    index = pd.DataFrame(rows).merge(poverty, on="cvegeo", how="left", validate="1:1")
    index = index.sort_values("cvegeo").reset_index(drop=True)

    OUT_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    index.to_parquet(OUT_PARQUET, index=False)
    index.to_csv(OUT_CSV, index=False)

    print(f"Wrote {len(index):,} municipalities")
    print(OUT_PARQUET)
    print(OUT_CSV)
    print(index[["cvegeo", "entidad", "municipio", "pobreza_pct"]].head().to_string(index=False))


if __name__ == "__main__":
    main()
