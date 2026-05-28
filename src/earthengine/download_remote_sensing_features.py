#!/usr/bin/env python3
"""Download municipal remote-sensing features from Earth Engine.

This script uses a local service-account key and writes the result directly to:
    data/features/municipal_remote_sensing_2020.csv
    data/features/municipal_remote_sensing_2020.parquet

It expects the municipal polygons to already exist as an Earth Engine table
asset with a `cvegeo` or `CVEGEO` property.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import ee
import pandas as pd
from ee.ee_exception import EEException


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROJECT = "arched-catwalk-331521"
DEFAULT_KEY = ROOT / ".secrets/earthengine/clave.json"
DEFAULT_ASSET = "projects/arched-catwalk-331521/assets/mexico_municipios_2020"
DEFAULT_OUT = ROOT / "data/features/municipal_remote_sensing_2020.csv"
DEFAULT_BBOX_INDEX = ROOT / "data/sentinel2/manifests/municipal_geometries_2020_index.parquet"


S2_BASE_BANDS = ["blue", "green", "red", "nir", "swir1", "swir2"]
S2_INDEX_BANDS = ["ndvi", "ndwi", "ndbi", "nbr"]
S2_ALL_BANDS = S2_BASE_BANDS + S2_INDEX_BANDS
DW_CLASSES = [
    "water",
    "trees",
    "grass",
    "flooded_vegetation",
    "crops",
    "shrub_and_scrub",
    "built",
    "bare",
    "snow_and_ice",
]
WORLDCOVER_CLASSES = {
    10: "tree_cover",
    20: "shrubland",
    30: "grassland",
    40: "cropland",
    50: "built_up",
    60: "bare_sparse_vegetation",
    70: "snow_ice",
    80: "permanent_water",
    90: "herbaceous_wetland",
    95: "mangroves",
    100: "moss_lichen",
}


def initialize(project: str, key_file: Path) -> None:
    with key_file.open("r", encoding="utf-8") as f:
        key = json.load(f)
    credentials = ee.ServiceAccountCredentials(key["client_email"], str(key_file))
    ee.Initialize(credentials=credentials, project=project)


def municipalities_from_bbox_index(path: Path, cve_ent: list[str] | None, limit: int | None) -> ee.FeatureCollection:
    df = pd.read_parquet(path)
    if cve_ent is not None:
        df = df[df["cve_ent"].isin(cve_ent)]
    if limit is not None:
        df = df.head(limit)

    features = []
    for row in df.itertuples(index=False):
        geometry = ee.Geometry.Rectangle(
            [row.bbox_min_lon, row.bbox_min_lat, row.bbox_max_lon, row.bbox_max_lat],
            proj="EPSG:4326",
            geodesic=False,
        )
        features.append(
            ee.Feature(
                geometry,
                {
                    "cvegeo": row.cvegeo,
                    "cve_ent": row.cve_ent,
                    "cve_mun": row.cve_mun,
                    "entidad": row.entidad,
                    "municipio": row.municipio,
                },
            )
        )
    return ee.FeatureCollection(features)


def normalize_municipality_feature(feature: ee.Feature, geometry_error: float, geometry_mode: str) -> ee.Feature:
    cvegeo = ee.Algorithms.If(feature.get("cvegeo"), feature.get("cvegeo"), feature.get("CVEGEO"))
    geometry = feature.geometry().buffer(distance=0, maxError=geometry_error).simplify(maxError=geometry_error)
    if geometry_mode == "bounds":
        geometry = geometry.bounds(maxError=geometry_error)
    return feature.setGeometry(geometry).set("cvegeo", ee.String(cvegeo))


def mask_s2_sr(image: ee.Image) -> ee.Image:
    scl = image.select("SCL")
    valid = (
        scl.neq(3)
        .And(scl.neq(8))
        .And(scl.neq(9))
        .And(scl.neq(10))
        .And(scl.neq(11))
    )

    scaled = (
        image.select(["B2", "B3", "B4", "B8", "B11", "B12"])
        .multiply(0.0001)
        .rename(S2_BASE_BANDS)
    )
    ndvi = scaled.normalizedDifference(["nir", "red"]).rename("ndvi")
    ndwi = scaled.normalizedDifference(["green", "nir"]).rename("ndwi")
    ndbi = scaled.normalizedDifference(["swir1", "nir"]).rename("ndbi")
    nbr = scaled.normalizedDifference(["nir", "swir2"]).rename("nbr")

    return (
        scaled.addBands([ndvi, ndwi, ndbi, nbr])
        .updateMask(valid)
        .copyProperties(image, ["system:time_start"])
    )


def build_feature_image(municipios: ee.FeatureCollection, year: int, modules: set[str]) -> ee.Image:
    start = ee.Date.fromYMD(year, 1, 1)
    end = ee.Date.fromYMD(year + 1, 1, 1)

    images = []
    if "s2" in modules:
        s2 = (
            ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
            .filterDate(start, end)
            .filterBounds(municipios)
            .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 60))
            .map(lambda img: img.set("month", ee.Date(img.get("system:time_start")).get("month")))
            .map(mask_s2_sr)
        )
        images.extend(
            [
                s2.median().rename([f"s2_annual_{band}_median" for band in S2_ALL_BANDS]),
                s2.reduce(ee.Reducer.percentile([10])).rename([f"s2_annual_{band}_p10" for band in S2_ALL_BANDS]),
                s2.reduce(ee.Reducer.percentile([90])).rename([f"s2_annual_{band}_p90" for band in S2_ALL_BANDS]),
                s2.filter(ee.Filter.inList("month", [1, 2, 3, 4, 11, 12]))
                .median()
                .rename([f"s2_dry_{band}_median" for band in S2_ALL_BANDS]),
                s2.filter(ee.Filter.inList("month", [5, 6, 7, 8, 9, 10]))
                .median()
                .rename([f"s2_rainy_{band}_median" for band in S2_ALL_BANDS]),
            ]
        )

    if "dw" in modules:
        dynamic_world = (
            ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1")
            .filterDate(start, end)
            .filterBounds(municipios)
        )
        dw_mode = dynamic_world.select("label").mode()
        images.append(
            ee.Image.cat(
                [dw_mode.eq(class_id).rename(f"dw_{name}_share") for class_id, name in enumerate(DW_CLASSES)]
            )
        )

    if "worldcover" in modules:
        worldcover = ee.ImageCollection("ESA/WorldCover/v100").first().select("Map")
        images.append(
            ee.Image.cat(
                [
                    worldcover.eq(class_id).rename(f"wc_{name}_share")
                    for class_id, name in WORLDCOVER_CLASSES.items()
                ]
            )
        )

    if "viirs" in modules:
        images.append(
            ee.ImageCollection("NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG")
            .filterDate(start, end)
            .select("avg_rad")
            .mean()
            .rename("viirs_avg_rad")
        )

    if not images:
        raise ValueError("At least one module is required.")
    return ee.Image.cat(images)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default=DEFAULT_PROJECT)
    parser.add_argument("--key-file", type=Path, default=DEFAULT_KEY)
    parser.add_argument("--municipal-asset", default=DEFAULT_ASSET)
    parser.add_argument("--bbox-index", type=Path, default=DEFAULT_BBOX_INDEX)
    parser.add_argument("--geometry-source", choices=["asset", "bbox-index"], default="asset")
    parser.add_argument("--year", type=int, default=2020)
    parser.add_argument("--scale", type=int, default=30)
    parser.add_argument("--tile-scale", type=int, default=4)
    parser.add_argument("--geometry-error", type=float, default=30, help="Geometry simplification tolerance in meters.")
    parser.add_argument("--geometry-mode", choices=["simplify", "bounds"], default="simplify")
    parser.add_argument("--limit", type=int, default=None, help="Optional smoke-test limit on number of municipalities.")
    parser.add_argument("--cve-ent", nargs="+", default=None, help="Optional state codes to filter, e.g. 01 09 15.")
    parser.add_argument(
        "--modules",
        nargs="+",
        choices=["s2", "dw", "worldcover", "viirs"],
        default=["s2", "worldcover", "viirs"],
        help="Feature groups to compute. Start with --modules worldcover viirs for a fast baseline.",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    initialize(args.project, args.key_file)

    if args.geometry_source == "bbox-index":
        municipios = municipalities_from_bbox_index(args.bbox_index, args.cve_ent, args.limit)
    else:
        municipios = ee.FeatureCollection(args.municipal_asset).map(
            lambda feature: normalize_municipality_feature(feature, args.geometry_error, args.geometry_mode)
        )
        if args.cve_ent is not None:
            municipios = municipios.filter(ee.Filter.inList("cve_ent", args.cve_ent))
        if args.limit is not None:
            municipios = municipios.limit(args.limit)
    feature_image = build_feature_image(municipios, args.year, set(args.modules))
    reducer = (
        ee.Reducer.mean()
        .combine(ee.Reducer.stdDev(), "", True)
        .combine(ee.Reducer.percentile([10, 50, 90]), "", True)
    )
    reduced = feature_image.reduceRegions(
        collection=municipios,
        reducer=reducer,
        scale=args.scale,
        tileScale=args.tile_scale,
    ).map(lambda feature: ee.Feature(None, feature.toDictionary()))

    try:
        df = ee.data.computeFeatures(
            {
                "expression": reduced,
                "fileFormat": "PANDAS_DATAFRAME",
                "workloadTag": f"municipal_rs_features_{args.year}",
            }
        )
    except EEException as exc:
        message = str(exc)
        if "not found" in message and args.municipal_asset in message:
            raise SystemExit(
                "Municipal Earth Engine asset not found.\n"
                f"Expected asset: {args.municipal_asset}\n"
                "Create/upload the municipal polygons first, then rerun this script."
            ) from exc
        raise

    if not isinstance(df, pd.DataFrame):
        df = pd.DataFrame(df)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    df.to_parquet(args.out.with_suffix(".parquet"), index=False)

    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns):,}")
    print(args.out)
    print(args.out.with_suffix(".parquet"))


if __name__ == "__main__":
    main()
