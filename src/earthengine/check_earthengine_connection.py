#!/usr/bin/env python3
"""Check Earth Engine service-account authentication without printing secrets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import ee


DEFAULT_PROJECT = "arched-catwalk-331521"
DEFAULT_KEY = Path(".secrets/earthengine/clave.json")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default=DEFAULT_PROJECT)
    parser.add_argument("--key-file", type=Path, default=DEFAULT_KEY)
    args = parser.parse_args()

    if not args.key_file.exists():
        raise SystemExit(f"Missing key file: {args.key_file}")

    with args.key_file.open("r", encoding="utf-8") as f:
        key = json.load(f)

    service_account = key.get("client_email")
    key_project = key.get("project_id")
    if not service_account:
        raise SystemExit("The key file does not include client_email.")

    credentials = ee.ServiceAccountCredentials(service_account, str(args.key_file))
    ee.Initialize(credentials=credentials, project=args.project)

    size = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").limit(1).size().getInfo()
    print("Earth Engine connection OK")
    print(f"Configured project: {args.project}")
    print(f"Key project: {key_project}")
    print(f"Service account: {service_account}")
    print(f"Sentinel-2 test collection size: {size}")


if __name__ == "__main__":
    main()

