#!/usr/bin/env python3
"""Build non-monetary ENIGH 2020 features aggregated by state.

The output intentionally excludes income, wages, salary and expenditure fields.
ENIGH is a household survey, so these features are state-level context features
that can be joined to municipalities by `cve_ent`; they are not municipal
estimates.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "data/raw/enigh_2020/extracted"
OUT = ROOT / "data/processed/enigh_2020/enigh_2020_nonmonetary_state_features.parquet"

VIV = BASE / "conjunto_de_datos_viviendas_enigh_2020_ns/conjunto_de_datos/conjunto_de_datos_viviendas_enigh_2020_ns.csv"
CH = BASE / "conjunto_de_datos_concentradohogar_enigh_2020_ns/conjunto_de_datos/conjunto_de_datos_concentradohogar_enigh_2020_ns.csv"
HOG = BASE / "conjunto_de_datos_hogares_enigh_2020_ns/conjunto_de_datos/conjunto_de_datos_hogares_enigh_2020_ns.csv"
POB = BASE / "conjunto_de_datos_poblacion_enigh_2020_ns/conjunto_de_datos/conjunto_de_datos_poblacion_enigh_2020_ns.csv"


def cve_ent_from_ubica_geo(series: pd.Series) -> pd.Series:
    return series.astype(str).str.extract(r"(\d+)")[0].str.zfill(5).str[:2]


def numeric(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    for col in cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col].replace({" ": np.nan, "&": np.nan}), errors="coerce")
    return df


def weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    mask = values.notna() & weights.notna()
    if not mask.any() or weights[mask].sum() == 0:
        return np.nan
    return float(np.average(values[mask], weights=weights[mask]))


def aggregate_weighted(df: pd.DataFrame, features: list[str], weight: str = "factor") -> pd.DataFrame:
    rows = []
    for cve_ent, group in df.groupby("cve_ent", sort=True):
        row = {"cve_ent": cve_ent}
        row["enigh_n_sample"] = len(group)
        row["enigh_weight_sum"] = group[weight].sum()
        for feature in features:
            row[feature] = weighted_mean(group[feature], group[weight])
        rows.append(row)
    return pd.DataFrame(rows)


def build_vivienda_features() -> pd.DataFrame:
    cols = [
        "folioviv", "ubica_geo", "tam_loc", "factor", "mat_pared", "mat_techos", "mat_pisos",
        "num_cuarto", "cuart_dorm", "disp_agua", "drenaje", "disp_elect", "combustible",
        "tot_resid", "lavadero", "fregadero", "regadera", "tinaco_azo", "cisterna",
        "calent_sol", "calent_gas", "medidor_luz", "bomba_agua", "tanque_gas",
        "aire_acond", "calefacc",
    ]
    df = pd.read_csv(VIV, usecols=cols)
    df["cve_ent"] = cve_ent_from_ubica_geo(df["ubica_geo"])
    df = numeric(df, [c for c in cols if c != "folioviv"])

    df["enigh_viv_rural_share"] = (df["tam_loc"] == 4).astype(float)
    df["enigh_viv_piso_tierra_share"] = (df["mat_pisos"] == 1).astype(float)
    df["enigh_viv_pared_no_solida_share"] = (df["mat_pared"] != 8).astype(float)
    df["enigh_viv_techo_fragil_share"] = df["mat_techos"].isin([1, 2, 6, 7]).astype(float)
    df["enigh_viv_sin_agua_dentro_share"] = (df["disp_agua"] != 1).astype(float)
    df["enigh_viv_sin_drenaje_red_share"] = (df["drenaje"] != 1).astype(float)
    df["enigh_viv_sin_electricidad_share"] = (df["disp_elect"] == 5).astype(float)
    df["enigh_viv_lena_carbon_share"] = (df["combustible"] == 1).astype(float)
    df["enigh_viv_hacinamiento_cuartos_share"] = (df["tot_resid"] / df["num_cuarto"].replace(0, np.nan) > 2.5).astype(float)
    df["enigh_viv_hacinamiento_dormitorios_share"] = (df["tot_resid"] / df["cuart_dorm"].replace(0, np.nan) > 2.5).astype(float)
    for col in ["lavadero", "fregadero", "regadera", "tinaco_azo", "cisterna", "calent_sol", "calent_gas", "medidor_luz", "bomba_agua", "tanque_gas", "aire_acond", "calefacc"]:
        df[f"enigh_viv_{col}_share"] = (df[col] == 1).astype(float)
    df["enigh_viv_tot_resid_mean"] = df["tot_resid"]
    df["enigh_viv_num_cuarto_mean"] = df["num_cuarto"]

    features = [c for c in df.columns if c.startswith("enigh_viv_")]
    out = aggregate_weighted(df, features)
    return out.rename(columns={"enigh_n_sample": "enigh_viv_sample", "enigh_weight_sum": "enigh_viv_weight_sum"})


def build_household_features() -> pd.DataFrame:
    ch_cols = [
        "folioviv", "foliohog", "ubica_geo", "factor", "clase_hog", "sexo_jefe", "edad_jefe",
        "educa_jefe", "tot_integ", "hombres", "mujeres", "mayores", "menores",
        "p12_64", "p65mas", "ocupados",
    ]
    h_cols = [
        "folioviv", "foliohog", "acc_alim1", "acc_alim2", "acc_alim3", "acc_alim4",
        "acc_alim5", "acc_alim6", "telefono", "celular", "tv_paga", "conex_inte",
        "num_auto", "num_moto", "num_bici", "num_radio", "num_tva", "num_tvd",
        "num_licua", "num_micro", "num_refri", "num_estuf", "num_lavad",
        "num_compu", "num_impre",
    ]
    ch = pd.read_csv(CH, usecols=ch_cols)
    h = pd.read_csv(HOG, usecols=h_cols)
    df = h.merge(ch, on=["folioviv", "foliohog"], how="inner", validate="1:1")
    df["cve_ent"] = cve_ent_from_ubica_geo(df["ubica_geo"])
    df = numeric(df, [c for c in df.columns if c not in {"folioviv", "foliohog", "cve_ent"}])

    df["enigh_hog_jefatura_femenina_share"] = (df["sexo_jefe"] == 2).astype(float)
    df["enigh_hog_jefe_primaria_o_menos_share"] = (df["educa_jefe"] <= 4).astype(float)
    df["enigh_hog_jefe_profesional_mas_share"] = (df["educa_jefe"] >= 10).astype(float)
    df["enigh_hog_edad_jefe_mean"] = df["edad_jefe"]
    df["enigh_hog_tamano_mean"] = df["tot_integ"]
    df["enigh_hog_menores_share_mean"] = df["menores"] / df["tot_integ"].replace(0, np.nan)
    df["enigh_hog_p65mas_share_mean"] = df["p65mas"] / df["tot_integ"].replace(0, np.nan)
    df["enigh_hog_ocupados_por_integrante_mean"] = df["ocupados"] / df["tot_integ"].replace(0, np.nan)
    df["enigh_hog_unipersonal_share"] = (df["tot_integ"] == 1).astype(float)

    acc_cols = [f"acc_alim{i}" for i in range(1, 7)]
    df["enigh_hog_inseguridad_alimentaria_any_share"] = df[acc_cols].eq(1).any(axis=1).astype(float)
    for col in acc_cols:
        df[f"enigh_hog_{col}_share"] = (df[col] == 1).astype(float)

    for col in ["telefono", "celular", "tv_paga", "conex_inte"]:
        df[f"enigh_hog_{col}_share"] = (df[col] == 1).astype(float)
    for col in ["num_auto", "num_moto", "num_bici", "num_radio", "num_tva", "num_tvd", "num_licua", "num_micro", "num_refri", "num_estuf", "num_lavad", "num_compu", "num_impre"]:
        df[f"enigh_hog_{col}_gt0_share"] = (df[col] > 0).astype(float)

    features = [c for c in df.columns if c.startswith("enigh_hog_")]
    out = aggregate_weighted(df, features)
    return out.rename(columns={"enigh_n_sample": "enigh_hog_sample", "enigh_weight_sum": "enigh_hog_weight_sum"})


def build_population_features() -> pd.DataFrame:
    ch = pd.read_csv(CH, usecols=["folioviv", "foliohog", "ubica_geo", "factor"])
    ch["cve_ent"] = cve_ent_from_ubica_geo(ch["ubica_geo"])
    cols = [
        "folioviv", "foliohog", "numren", "sexo", "edad", "disc_camin", "disc_ver",
        "disc_brazo", "disc_apren", "disc_oir", "disc_vest", "disc_habla", "disc_acti",
        "hablaind", "etnia", "alfabetism", "asis_esc", "nivelaprob", "segsoc",
        "pop_insabi", "diabetes", "pres_alta",
    ]
    p = pd.read_csv(POB, usecols=cols)
    df = p.merge(ch, on=["folioviv", "foliohog"], how="left", validate="many_to_one")
    df = numeric(df, [c for c in df.columns if c not in {"folioviv", "foliohog", "cve_ent"}])

    df["enigh_pob_mujer_share"] = (df["sexo"] == 2).astype(float)
    df["enigh_pob_edad_mean"] = df["edad"]
    df["enigh_pob_menor_15_share"] = (df["edad"] < 15).astype(float)
    df["enigh_pob_65mas_share"] = (df["edad"] >= 65).astype(float)
    disc_cols = ["disc_camin", "disc_ver", "disc_brazo", "disc_apren", "disc_oir", "disc_vest", "disc_habla", "disc_acti"]
    df["enigh_pob_discapacidad_o_dificultad_share"] = df[disc_cols].isin([1, 2, 3]).any(axis=1).astype(float)
    df["enigh_pob_habla_indigena_share"] = (df["hablaind"] == 1).astype(float)
    df["enigh_pob_autoadscripcion_indigena_share"] = (df["etnia"] == 1).astype(float)
    df["enigh_pob_alfabeta_share"] = (df["alfabetism"] == 1).astype(float)
    df["enigh_pob_asiste_escuela_share"] = (df["asis_esc"] == 1).astype(float)
    df["enigh_pob_secundaria_mas_share"] = (df["nivelaprob"] >= 3).astype(float)
    df["enigh_pob_profesional_mas_share"] = (df["nivelaprob"] >= 7).astype(float)
    df["enigh_pob_con_segsoc_share"] = (df["segsoc"] == 1).astype(float)
    df["enigh_pob_pop_insabi_share"] = (df["pop_insabi"] == 1).astype(float)
    df["enigh_pob_diabetes_share"] = (df["diabetes"] == 1).astype(float)
    df["enigh_pob_presion_alta_share"] = (df["pres_alta"] == 1).astype(float)

    features = [c for c in df.columns if c.startswith("enigh_pob_")]
    out = aggregate_weighted(df, features)
    return out.rename(columns={"enigh_n_sample": "enigh_pob_sample", "enigh_weight_sum": "enigh_pob_weight_sum"})


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    vivienda = build_vivienda_features()
    hogares = build_household_features()
    poblacion = build_population_features()
    out = vivienda.merge(hogares, on="cve_ent", how="outer").merge(poblacion, on="cve_ent", how="outer")
    out = out.sort_values("cve_ent").reset_index(drop=True)
    out.to_parquet(OUT, index=False)
    out.to_csv(OUT.with_suffix(".csv"), index=False)

    readme = OUT.parent / "README.md"
    readme.write_text(
        "# ENIGH 2020 non-monetary state features\n\n"
        "Fuente: INEGI ENIGH 2020 Nueva serie, microdatos CSV.\n\n"
        "Estas variables excluyen ingresos, salarios y gasto. Se agregan por entidad federativa con el factor de expansion de ENIGH y se unen a municipios por `cve_ent`. No son estimaciones municipales.\n",
        encoding="utf-8",
    )
    print(f"Rows: {len(out):,}")
    print(f"Columns: {len(out.columns):,}")
    print(OUT)


if __name__ == "__main__":
    main()

