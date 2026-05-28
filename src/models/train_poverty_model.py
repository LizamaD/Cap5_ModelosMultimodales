#!/usr/bin/env python3
"""Train tabular poverty models from municipal remote-sensing features."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBRegressor
except Exception:  # pragma: no cover
    XGBRegressor = None


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/features/municipal_modeling_table_2020.parquet"
OUT_DIR = ROOT / "models/pobreza_municipal_2020"
RESULTS = ROOT / "results/modeling/pobreza_municipal_2020"
TARGET = "pobreza_pct"
ID_COLS = {
    "cvegeo",
    "cve_ent",
    "entidad",
    "cve_mun",
    "municipio",
    "poblacion",
    "pobreza_pct",
    "pobreza_extrema_pct",
}


def metrics(y_true, y_pred) -> dict:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(mean_squared_error(y_true, y_pred, squared=False)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def make_models(random_state: int) -> dict:
    models = {
        "ridge": Ridge(alpha=10.0),
        "hist_gradient_boosting": HistGradientBoostingRegressor(
            max_iter=400,
            learning_rate=0.04,
            l2_regularization=0.05,
            random_state=random_state,
        ),
        "random_forest": RandomForestRegressor(
            n_estimators=500,
            min_samples_leaf=3,
            n_jobs=-1,
            random_state=random_state,
        ),
    }
    if XGBRegressor is not None:
        models["xgboost"] = XGBRegressor(
            n_estimators=700,
            max_depth=3,
            learning_rate=0.03,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=2.0,
            objective="reg:squarederror",
            n_jobs=-1,
            random_state=random_state,
        )
    return models


def split_data(df: pd.DataFrame, split: str, random_state: int):
    idx = np.arange(len(df))
    if split == "entity":
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=random_state)
        train_idx, test_idx = next(splitter.split(idx, groups=df["cve_ent"]))
    elif split == "random":
        train_idx, test_idx = train_test_split(idx, test_size=0.2, random_state=random_state)
    else:
        raise ValueError(f"Unknown split: {split}")
    return train_idx, test_idx


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--split", choices=["random", "entity"], default="entity")
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    if not args.data.exists():
        raise SystemExit(
            f"Missing {args.data}. Run src/features/prepare_remote_sensing_features.py "
            "after exporting features from Earth Engine."
        )

    df = pd.read_parquet(args.data)
    df = df.dropna(subset=[TARGET]).reset_index(drop=True)
    feature_cols = [
        c for c in df.columns
        if c not in ID_COLS and pd.api.types.is_numeric_dtype(df[c])
    ]
    if not feature_cols:
        raise SystemExit("No numeric feature columns found.")

    X = df[feature_cols]
    y = df[TARGET].astype(float)
    train_idx, test_idx = split_data(df, args.split, args.random_state)

    numeric_preprocess = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[("num", numeric_preprocess, feature_cols)],
        remainder="drop",
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)

    rows = []
    predictions = df.loc[test_idx, ["cvegeo", "entidad", "municipio", TARGET]].copy()

    for name, estimator in make_models(args.random_state).items():
        pipe = Pipeline(steps=[("preprocess", preprocessor), ("model", estimator)])
        pipe.fit(X.iloc[train_idx], y.iloc[train_idx])
        pred = pipe.predict(X.iloc[test_idx])
        m = metrics(y.iloc[test_idx], pred)
        m.update({"model": name, "split": args.split, "n_features": len(feature_cols)})
        rows.append(m)
        predictions[f"pred_{name}"] = pred
        joblib.dump(pipe, OUT_DIR / f"{name}_{args.split}.joblib")

    metrics_df = pd.DataFrame(rows).sort_values("mae")
    metrics_df.to_csv(RESULTS / f"metrics_{args.split}.csv", index=False)
    predictions.to_csv(RESULTS / f"predictions_{args.split}.csv", index=False)
    (RESULTS / f"feature_columns_{args.split}.json").write_text(
        json.dumps(feature_cols, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(metrics_df.to_string(index=False))
    print(RESULTS)


if __name__ == "__main__":
    main()

