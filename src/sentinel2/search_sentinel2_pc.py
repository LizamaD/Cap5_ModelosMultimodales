#!/usr/bin/env python3
"""Search Microsoft Planetary Computer STAC for Sentinel-2 L2A scenes.

Outputs:
- data/sentinel2/raw/stac/sentinel2_l2a_mexico_2020_items.jsonl.gz
- data/sentinel2/manifests/sentinel2_l2a_mexico_2020_item_summary.parquet
- data/sentinel2/manifests/sentinel2_l2a_mexico_2020_assets.parquet
"""

from __future__ import annotations

import gzip
import json
import time
from datetime import date
from pathlib import Path

import pandas as pd
import requests


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/sentinel2_2020_config.json"
RAW_JSONL = ROOT / "data/sentinel2/raw/stac/sentinel2_l2a_mexico_2020_items.jsonl.gz"
ITEMS_PARQUET = ROOT / "data/sentinel2/manifests/sentinel2_l2a_mexico_2020_item_summary.parquet"
ASSETS_PARQUET = ROOT / "data/sentinel2/manifests/sentinel2_l2a_mexico_2020_assets.parquet"


def post_with_retry(url: str, payload: dict, retries: int = 5) -> dict:
    for attempt in range(retries):
        response = requests.post(url, json=payload, timeout=60)
        if response.status_code in {429, 500, 502, 503, 504}:
            wait = 2 ** attempt
            print(f"STAC retry {attempt + 1}/{retries}; status={response.status_code}; wait={wait}s")
            time.sleep(wait)
            continue
        response.raise_for_status()
        return response.json()
    response.raise_for_status()
    raise RuntimeError("unreachable")


def main() -> None:
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    bands = cfg["bands_10m"] + cfg["bands_20m"] + ["visual"]
    year = int(cfg["year"])

    RAW_JSONL.parent.mkdir(parents=True, exist_ok=True)
    ITEMS_PARQUET.parent.mkdir(parents=True, exist_ok=True)

    item_rows = []
    asset_rows = []
    total = 0
    with gzip.open(RAW_JSONL, "wt", encoding="utf-8") as sink:
        for month in range(1, 13):
            start = date(year, month, 1)
            end = date(year + int(month == 12), 1 if month == 12 else month + 1, 1)
            payload = {
                "collections": [cfg["collection"]],
                "bbox": cfg["country_bbox"],
                "datetime": f"{start.isoformat()}/{end.isoformat()}",
                "limit": 100,
                "query": {"eo:cloud_cover": {"lt": cfg["max_cloud_cover"]}},
            }
            next_payload = payload
            month_total = 0
            print(f"Searching {start:%Y-%m}", flush=True)

            while True:
                data = post_with_retry(cfg["stac_api"], next_payload)
                features = data.get("features", [])
                for item in features:
                    sink.write(json.dumps(item, ensure_ascii=False) + "\n")
                    props = item.get("properties", {})
                    bbox = item.get("bbox", [None, None, None, None])
                    item_rows.append(
                        {
                            "item_id": item["id"],
                            "datetime": props.get("datetime"),
                            "year": int(str(props.get("datetime", "0000"))[:4]),
                            "month": int(str(props.get("datetime", "0000-00"))[5:7]),
                            "cloud_cover": props.get("eo:cloud_cover"),
                            "s2_mgrs_tile": props.get("s2:mgrs_tile"),
                            "platform": props.get("platform"),
                            "bbox_min_lon": bbox[0],
                            "bbox_min_lat": bbox[1],
                            "bbox_max_lon": bbox[2],
                            "bbox_max_lat": bbox[3],
                        }
                    )
                    for band in bands:
                        asset = item.get("assets", {}).get(band)
                        if not asset:
                            continue
                        asset_rows.append(
                            {
                                "item_id": item["id"],
                                "band": band,
                                "href": asset.get("href"),
                                "title": asset.get("title"),
                                "type": asset.get("type"),
                            }
                        )

                total += len(features)
                month_total += len(features)
                print(f"  fetched {month_total:,} this month; {total:,} total", flush=True)

                next_link = next((link for link in data.get("links", []) if link.get("rel") == "next"), None)
                if not next_link:
                    break
                next_payload = next_link.get("body", next_payload)

    items = pd.DataFrame(item_rows).drop_duplicates("item_id").sort_values(["datetime", "item_id"])
    assets = pd.DataFrame(asset_rows).drop_duplicates(["item_id", "band"]).sort_values(["item_id", "band"])
    items.to_parquet(ITEMS_PARQUET, index=False)
    assets.to_parquet(ASSETS_PARQUET, index=False)

    print(f"Items: {len(items):,}")
    print(f"Assets: {len(assets):,}")
    print(ITEMS_PARQUET)
    print(ASSETS_PARQUET)


if __name__ == "__main__":
    main()
