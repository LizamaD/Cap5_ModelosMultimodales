#!/usr/bin/env python3
"""Compare ENIGH-only vs ENIGH+satellite classifiers for CONEVAL poverty.

The target is the official CONEVAL `pobreza` label joined person-by-person to
ENIGH 2020. Predictors deliberately exclude income, wage and expenditure fields.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/features/enigh_coneval_poverty_microdata_2020.parquet"
RESULTS = ROOT / "results/modeling/enigh_coneval_satellite_poverty_microdata_2020"
FIGURES = ROOT / "results/figures/enigh_coneval_satellite_poverty_microdata_2020"
RANDOM_STATE = 42


def get_features(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    enigh = [c for c in df.columns if c.startswith("enigh_")]
    satellite = [c for c in df.columns if c.startswith(("wc_", "viirs_"))]
    return enigh, satellite


def make_models() -> dict[str, Pipeline]:
    return {
        "logit": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(max_iter=1500, solver="lbfgs", random_state=RANDOM_STATE),
                ),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=180,
                        min_samples_leaf=30,
                        max_features="sqrt",
                        n_jobs=-1,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "xgboost": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    XGBClassifier(
                        n_estimators=260,
                        max_depth=4,
                        learning_rate=0.05,
                        subsample=0.85,
                        colsample_bytree=0.85,
                        reg_lambda=1.0,
                        objective="binary:logistic",
                        eval_metric="logloss",
                        tree_method="hist",
                        n_jobs=-1,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


def weighted_metrics(y_true: np.ndarray, prob: np.ndarray, weight: np.ndarray) -> dict[str, float]:
    pred = (prob >= 0.5).astype(int)
    return {
        "roc_auc": roc_auc_score(y_true, prob, sample_weight=weight),
        "average_precision": average_precision_score(y_true, prob, sample_weight=weight),
        "log_loss": log_loss(y_true, prob, sample_weight=weight, labels=[0, 1]),
        "brier": brier_score_loss(y_true, prob, sample_weight=weight),
        "accuracy": accuracy_score(y_true, pred, sample_weight=weight),
        "balanced_accuracy": balanced_accuracy_score(y_true, pred, sample_weight=weight),
        "precision": precision_score(y_true, pred, sample_weight=weight, zero_division=0),
        "recall": recall_score(y_true, pred, sample_weight=weight, zero_division=0),
        "f1": f1_score(y_true, pred, sample_weight=weight, zero_division=0),
    }


def feature_importance(pipe: Pipeline, features: list[str]) -> pd.DataFrame:
    model = pipe.named_steps["model"]
    if hasattr(model, "feature_importances_"):
        values = model.feature_importances_
        kind = "model_importance"
    elif hasattr(model, "coef_"):
        values = np.abs(model.coef_[0])
        kind = "abs_standardized_coef"
    else:
        values = np.zeros(len(features))
        kind = "not_available"
    return (
        pd.DataFrame({"feature": features, "importance": values, "importance_type": kind})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def entity_diagnostics(preds: pd.DataFrame, model_name: str, feature_set: str) -> pd.DataFrame:
    subset = preds[(preds["model"] == model_name) & (preds["feature_set"] == feature_set)].copy()
    rows = []
    for ent, g in subset.groupby("cve_ent", sort=True):
        w = g["factor_coneval"].to_numpy()
        y = g["target_pobreza"].to_numpy()
        p = g["prob_pobreza"].to_numpy()
        row = {
            "cve_ent": ent,
            "n_personas_test": len(g),
            "pobreza_real_ponderada": np.average(y, weights=w),
            "pobreza_predicha_media_ponderada": np.average(p, weights=w),
        }
        row["roc_auc"] = roc_auc_score(y, p, sample_weight=w) if len(np.unique(y)) == 2 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def save_plots(metrics: pd.DataFrame, predictions: pd.DataFrame, importances: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid")
    palette = {"enigh": "#4C78A8", "enigh_satellite": "#F58518"}

    plot_metrics = metrics.melt(
        id_vars=["model", "feature_set"],
        value_vars=["roc_auc", "average_precision", "f1", "balanced_accuracy"],
        var_name="metric",
        value_name="value",
    )
    fig, ax = plt.subplots(figsize=(10, 5.5))
    sns.barplot(data=plot_metrics, x="metric", y="value", hue="feature_set", ax=ax, palette=palette)
    ax.set_title("Desempeno ponderado en test por set de variables")
    ax.set_xlabel("")
    ax.set_ylabel("Valor")
    ax.set_ylim(0, 1)
    ax.legend(title="")
    fig.tight_layout()
    fig.savefig(FIGURES / "metricas_comparativas.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    for (model, feature_set), g in predictions.groupby(["model", "feature_set"]):
        y = g["target_pobreza"].to_numpy()
        p = g["prob_pobreza"].to_numpy()
        w = g["factor_coneval"].to_numpy()
        fpr, tpr, _ = roc_curve(y, p, sample_weight=w)
        precision, recall, _ = precision_recall_curve(y, p, sample_weight=w)
        label = f"{model} | {feature_set}"
        ls = "-" if feature_set == "enigh_satellite" else "--"
        axes[0].plot(fpr, tpr, linestyle=ls, label=label)
        axes[1].plot(recall, precision, linestyle=ls, label=label)
    axes[0].plot([0, 1], [0, 1], color="0.5", linewidth=1)
    axes[0].set_title("Curvas ROC ponderadas")
    axes[0].set_xlabel("Falsos positivos")
    axes[0].set_ylabel("Verdaderos positivos")
    axes[1].set_title("Curvas precision-recall ponderadas")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    for ax in axes:
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "curvas_roc_pr.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(12, 7.5))
    ordered = metrics.sort_values(["model", "feature_set"])
    for ax, row in zip(axes.flat, ordered.to_dict("records")):
        g = predictions[(predictions["model"] == row["model"]) & (predictions["feature_set"] == row["feature_set"])]
        y = g["target_pobreza"].to_numpy()
        pred = (g["prob_pobreza"].to_numpy() >= 0.5).astype(int)
        w = g["factor_coneval"].to_numpy()
        cm = confusion_matrix(y, pred, sample_weight=w, normalize="true")
        sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", cbar=False, ax=ax)
        ax.set_title(f"{row['model']} | {row['feature_set']}")
        ax.set_xlabel("Predicho")
        ax.set_ylabel("Real")
        ax.set_xticklabels(["no pobre", "pobre"])
        ax.set_yticklabels(["no pobre", "pobre"], rotation=0)
    fig.tight_layout()
    fig.savefig(FIGURES / "matrices_confusion_normalizadas.png", dpi=180)
    plt.close(fig)

    top = importances.head(25).sort_values("importance")
    fig, ax = plt.subplots(figsize=(9, 7))
    colors = np.where(top["feature"].str.startswith(("wc_", "viirs_")), "#F58518", "#4C78A8")
    ax.barh(top["feature"], top["importance"], color=colors)
    ax.set_title("Variables mas importantes del mejor modelo combinado")
    ax.set_xlabel(top["importance_type"].iloc[0] if len(top) else "importance")
    fig.tight_layout()
    fig.savefig(FIGURES / "importancia_mejor_modelo_combinado.png", dpi=180)
    plt.close(fig)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(DATA)
    enigh_features, satellite_features = get_features(df)
    feature_sets = {
        "enigh": enigh_features,
        "enigh_satellite": enigh_features + satellite_features,
    }

    y = df["target_pobreza"].astype(int).to_numpy()
    weights = df["factor_coneval"].astype(float).to_numpy()
    groups = df["folioviv"].astype(str) + "_" + df["foliohog"].astype(str)
    split = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    train_idx, test_idx = next(split.split(df, y, groups=groups))

    rows = []
    pred_frames = []
    fitted: dict[tuple[str, str], Pipeline] = {}

    for feature_set, features in feature_sets.items():
        X = df[features]
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        w_train, w_test = weights[train_idx], weights[test_idx]
        w_train = w_train / np.mean(w_train)

        for model_name, pipe in make_models().items():
            print(f"Training {model_name} with {feature_set} ({len(features)} features)")
            pipe.fit(X_train, y_train, model__sample_weight=w_train)
            prob = pipe.predict_proba(X_test)[:, 1]
            row = {
                "model": model_name,
                "feature_set": feature_set,
                "n_features": len(features),
                "n_train": len(train_idx),
                "n_test": len(test_idx),
                **weighted_metrics(y_test, prob, w_test),
            }
            rows.append(row)
            pred_frames.append(
                pd.DataFrame(
                    {
                        "model": model_name,
                        "feature_set": feature_set,
                        "folioviv": df.iloc[test_idx]["folioviv"].to_numpy(),
                        "foliohog": df.iloc[test_idx]["foliohog"].to_numpy(),
                        "numren": df.iloc[test_idx]["numren"].to_numpy(),
                        "cvegeo": df.iloc[test_idx]["cvegeo"].to_numpy(),
                        "cve_ent": df.iloc[test_idx]["cve_ent"].to_numpy(),
                        "factor_coneval": w_test,
                        "target_pobreza": y_test,
                        "prob_pobreza": prob,
                        "pred_pobreza_05": (prob >= 0.5).astype(int),
                    }
                )
            )
            fitted[(model_name, feature_set)] = pipe

    metrics = pd.DataFrame(rows).sort_values(["model", "feature_set"]).reset_index(drop=True)
    predictions = pd.concat(pred_frames, ignore_index=True)

    gain = (
        metrics.pivot(index="model", columns="feature_set", values=["roc_auc", "average_precision", "f1", "log_loss"])
        .reset_index()
    )
    gain.columns = ["_".join([x for x in col if x]) for col in gain.columns.to_flat_index()]
    for metric in ["roc_auc", "average_precision", "f1"]:
        gain[f"delta_{metric}_sat_minus_enigh"] = gain[f"{metric}_enigh_satellite"] - gain[f"{metric}_enigh"]
    gain["delta_log_loss_sat_minus_enigh"] = gain["log_loss_enigh_satellite"] - gain["log_loss_enigh"]

    combined = metrics[metrics["feature_set"] == "enigh_satellite"].sort_values("roc_auc", ascending=False).iloc[0]
    best_key = (combined["model"], combined["feature_set"])
    best_features = feature_sets[best_key[1]]
    importances = feature_importance(fitted[best_key], best_features)
    importances.insert(0, "model", best_key[0])
    importances.insert(1, "feature_set", best_key[1])

    diagnostics = entity_diagnostics(predictions, best_key[0], best_key[1])

    dataset_summary = pd.DataFrame(
        {
            "metric": [
                "personas_total",
                "hogares_total",
                "municipios_total",
                "personas_train",
                "personas_test",
                "hogares_train",
                "hogares_test",
                "tasa_pobreza_total_ponderada",
                "tasa_pobreza_train_ponderada",
                "tasa_pobreza_test_ponderada",
                "variables_enigh",
                "variables_satelitales",
            ],
            "value": [
                len(df),
                groups.nunique(),
                df["cvegeo"].nunique(),
                len(train_idx),
                len(test_idx),
                groups.iloc[train_idx].nunique(),
                groups.iloc[test_idx].nunique(),
                np.average(y, weights=weights),
                np.average(y[train_idx], weights=weights[train_idx]),
                np.average(y[test_idx], weights=weights[test_idx]),
                len(enigh_features),
                len(satellite_features),
            ],
        }
    )

    metrics.to_csv(RESULTS / "comparison_metrics_household_split.csv", index=False)
    gain.to_csv(RESULTS / "satellite_gain_by_model.csv", index=False)
    predictions.to_csv(RESULTS / "predictions_household_split.csv", index=False)
    importances.to_csv(RESULTS / "feature_importance_best_combined.csv", index=False)
    diagnostics.to_csv(RESULTS / "entity_diagnostics_best_combined.csv", index=False)
    dataset_summary.to_csv(RESULTS / "dataset_summary.csv", index=False)

    save_plots(metrics, predictions, importances)

    print("\nMetrics")
    print(metrics[["model", "feature_set", "roc_auc", "average_precision", "f1", "log_loss"]].to_string(index=False))
    print("\nSatellite gain")
    print(gain.to_string(index=False))
    print(f"\nBest combined model: {best_key[0]}")
    print(f"Saved results in {RESULTS}")
    print(f"Saved figures in {FIGURES}")


if __name__ == "__main__":
    main()
