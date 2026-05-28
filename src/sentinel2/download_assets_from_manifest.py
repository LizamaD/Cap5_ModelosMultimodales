#!/usr/bin/env python3
"""Download selected full Sentinel-2 COG assets from the STAC asset manifest.

This is intentionally conservative. Full granules are large; for modeling we
usually want chips or cloud-masked composites instead of every raw band.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import requests


ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "data/sentinel2/manifests/sentinel2_l2a_mexico_2020_assets.parquet"
OUT_DIR = ROOT / "data/sentinel2/raw/assets"
SIGN_URL = "https://planetarycomputer.microsoft.com/api/sas/v1/sign"


def signed_href(href: str) -> str:
    for attempt in range(6):
        r = requests.get(SIGN_URL, params={"href": href}, timeout=60)
        if r.status_code == 429:
            wait = int(r.headers.get("Retry-After", "10"))
            time.sleep(wait)
            continue
        r.raise_for_status()
        data = r.json()
        return data.get("href", href)
    raise RuntimeError("Could not sign Planetary Computer URL after retries.")


def download(url: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with path.open("wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bands", nargs="+", default=["visual"], help="Bands/assets to download, e.g. visual B02 B03 B04 B08.")
    parser.add_argument("--max-items", type=int, default=3, help="Safety cap on number of STAC items.")
    parser.add_argument("--mgrs-tile", default=None, help="Optional MGRS tile filter, e.g. 14QMG.")
    args = parser.parse_args()

    assets = pd.read_parquet(ASSETS)
    selected = assets[assets["band"].isin(args.bands)].copy()
    if args.mgrs_tile:
        selected = selected[selected["item_id"].str.contains(f"_T{args.mgrs_tile}_", regex=False)]

    keep_items = selected["item_id"].drop_duplicates().head(args.max_items)
    selected = selected[selected["item_id"].isin(keep_items)]
    if selected.empty:
        raise SystemExit("No assets matched the filters.")

    for row in selected.itertuples(index=False):
        parsed = urlparse(row.href)
        filename = Path(parsed.path).name
        out = OUT_DIR / f"band={row.band}" / row.item_id / filename
        if out.exists() and out.stat().st_size > 0:
            print(f"skip existing {out}")
            continue
        print(f"download {row.band} {row.item_id}")
        download(signed_href(row.href), out)
        print(out)


if __name__ == "__main__":
    main()
