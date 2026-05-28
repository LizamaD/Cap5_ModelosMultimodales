#!/usr/bin/env python3
"""Prepare Earth Engine CSV exports for local modeling.

Expected input:
    data/features/municipal_remote_sensing_2020.csv

Output:
    data/features/municipal_modeling_table_2020.parquet
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RS = ROOT / "data/features/municipal_remote_sensing_2020.csv"
TARGETS = ROOT / "data/processed/coneval_pobreza_municipal_2020_tasas.parquet"
OUT = ROOT / "data/features/municipal_modeling_table_2020.parquet"


def normalize_cvegeo(series: pd.Series) -> pd.Series:
    return series.astype(str).str.extract(r"(\d+)")[0].str.zfill(5)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--remote-sensing-csv", type=Path, default=DEFAULT_RS)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    if not args.remote_sensing_csv.exists():
        raise SystemExit(
            f"Missing {args.remote_sensing_csv}. Export it from Earth Engine first "
            "using earthengine/export_municipal_remote_sensing_2020.js"
        )

    rs = pd.read_csv(args.remote_sensing_csv)
    if "cvegeo" not in rs.columns:
        candidates = [c for c in rs.columns if c.lower() in {"cvegeo", "cve_geo", "cve_mun"}]
        if not candidates:
            raise SystemExit("Remote-sensing CSV must include a cvegeo column.")
        rs = rs.rename(columns={candidates[0]: "cvegeo"})

    rs["cvegeo"] = normalize_cvegeo(rs["cvegeo"])
    duplicate_metadata = ["cve_ent", "cve_mun", "entidad", "municipio"]
    rs = rs.drop(columns=[c for c in [".geo", "geo", "system:index", *duplicate_metadata] if c in rs.columns], errors="ignore")

    for col in rs.columns:
        if col != "cvegeo":
            rs[col] = pd.to_numeric(rs[col], errors="coerce")

    targets = pd.read_parquet(TARGETS)
    keep = ["cvegeo", "cve_ent", "entidad", "cve_mun", "municipio", "poblacion", "pobreza_pct", "pobreza_extrema_pct"]
    targets = targets[keep].copy()

    table = targets.merge(rs, on="cvegeo", how="left", validate="1:1")
    feature_cols = [c for c in table.columns if c not in keep]
    missing_feature_share = table[feature_cols].isna().mean(axis=1)
    table["rs_missing_feature_share"] = missing_feature_share

    # Drop all-empty remote-sensing columns; keep partial columns for imputation in training.
    all_empty = [c for c in feature_cols if table[c].isna().all()]
    table = table.drop(columns=all_empty)
    table = table.replace([np.inf, -np.inf], np.nan)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(args.out, index=False)
    table.to_csv(args.out.with_suffix(".csv"), index=False)

    print(f"Rows: {len(table):,}")
    print(f"Columns: {len(table.columns):,}")
    print(f"Dropped all-empty columns: {len(all_empty):,}")
    print(args.out)


if __name__ == "__main__":
    main()
