#!/usr/bin/env python3
"""Build ENIGH 2020 microdata joined with CONEVAL's official poverty label.

The CONEVAL file is used only for identifiers and the `pobreza` target. Income,
wage, expenditure and other CONEVAL poverty dimensions are intentionally not
used as predictors.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
ENIGH_BASE = ROOT / "data/raw/enigh_2020/extracted"
CONEVAL = ROOT / "data/raw/coneval_2020/extracted/Base final/pobreza_20.csv"
SATELLITE = ROOT / "data/features/municipal_remote_sensing_2020.parquet"
OUT = ROOT / "data/features/enigh_coneval_poverty_microdata_2020.parquet"

VIV = ENIGH_BASE / "conjunto_de_datos_viviendas_enigh_2020_ns/conjunto_de_datos/conjunto_de_datos_viviendas_enigh_2020_ns.csv"
CH = ENIGH_BASE / "conjunto_de_datos_concentradohogar_enigh_2020_ns/conjunto_de_datos/conjunto_de_datos_concentradohogar_enigh_2020_ns.csv"
HOG = ENIGH_BASE / "conjunto_de_datos_hogares_enigh_2020_ns/conjunto_de_datos/conjunto_de_datos_hogares_enigh_2020_ns.csv"
POB = ENIGH_BASE / "conjunto_de_datos_poblacion_enigh_2020_ns/conjunto_de_datos/conjunto_de_datos_poblacion_enigh_2020_ns.csv"


def zfill_geo(series: pd.Series) -> pd.Series:
    return series.astype(str).str.extract(r"(\d+)")[0].str.zfill(5)


def numeric(df: pd.DataFrame, exclude: set[str]) -> pd.DataFrame:
    for col in df.columns:
        if col not in exclude:
            df[col] = pd.to_numeric(df[col].replace({" ": np.nan, "&": np.nan}), errors="coerce")
    return df


def build_vivienda() -> pd.DataFrame:
    cols = [
        "folioviv", "tipo_viv", "mat_pared", "mat_techos", "mat_pisos",
        "cocina", "cocina_dor", "cuart_dorm", "num_cuarto", "disp_agua",
        "drenaje", "disp_elect", "combustible", "tot_resid", "lavadero",
        "fregadero", "regadera", "tinaco_azo", "cisterna", "calent_sol",
        "calent_gas", "medidor_luz", "bomba_agua", "tanque_gas",
        "aire_acond", "calefacc", "tam_loc", "est_socio",
    ]
    df = pd.read_csv(VIV, usecols=cols, low_memory=False)
    df = numeric(df, {"folioviv"})
    out = df[["folioviv"]].copy()
    out["enigh_viv_rural"] = (df["tam_loc"] == 4).astype(int)
    out["enigh_viv_piso_tierra"] = (df["mat_pisos"] == 1).astype(int)
    out["enigh_viv_pared_no_solida"] = (df["mat_pared"] != 8).astype(int)
    out["enigh_viv_techo_fragil"] = df["mat_techos"].isin([1, 2, 6, 7]).astype(int)
    out["enigh_viv_sin_agua_dentro"] = (df["disp_agua"] != 1).astype(int)
    out["enigh_viv_sin_drenaje_red"] = (df["drenaje"] != 1).astype(int)
    out["enigh_viv_sin_electricidad"] = (df["disp_elect"] == 5).astype(int)
    out["enigh_viv_lena_carbon"] = (df["combustible"] == 1).astype(int)
    out["enigh_viv_hacinamiento_cuartos"] = (df["tot_resid"] / df["num_cuarto"].replace(0, np.nan) > 2.5).astype(int)
    out["enigh_viv_hacinamiento_dormitorios"] = (df["tot_resid"] / df["cuart_dorm"].replace(0, np.nan) > 2.5).astype(int)
    out["enigh_viv_tot_resid"] = df["tot_resid"]
    out["enigh_viv_num_cuarto"] = df["num_cuarto"]
    out["enigh_viv_cuart_dorm"] = df["cuart_dorm"]
    out["enigh_viv_est_socio"] = df["est_socio"]
    for col in [
        "cocina", "cocina_dor", "lavadero", "fregadero", "regadera",
        "tinaco_azo", "cisterna", "calent_sol", "calent_gas",
        "medidor_luz", "bomba_agua", "tanque_gas", "aire_acond", "calefacc",
    ]:
        out[f"enigh_viv_{col}"] = (df[col] == 1).astype(int)
    return out


def build_hogar() -> pd.DataFrame:
    ch_cols = [
        "folioviv", "foliohog", "clase_hog", "sexo_jefe", "edad_jefe",
        "educa_jefe", "tot_integ", "hombres", "mujeres", "mayores",
        "menores", "p12_64", "p65mas", "ocupados",
    ]
    h_cols = [
        "folioviv", "foliohog", "acc_alim1", "acc_alim2", "acc_alim3",
        "acc_alim4", "acc_alim5", "acc_alim6", "telefono", "celular",
        "tv_paga", "conex_inte", "num_auto", "num_moto", "num_bici",
        "num_radio", "num_tva", "num_tvd", "num_licua", "num_micro",
        "num_refri", "num_estuf", "num_lavad", "num_compu", "num_impre",
    ]
    ch = pd.read_csv(CH, usecols=ch_cols, low_memory=False)
    h = pd.read_csv(HOG, usecols=h_cols, low_memory=False)
    df = h.merge(ch, on=["folioviv", "foliohog"], how="inner", validate="1:1")
    df = numeric(df, {"folioviv", "foliohog"})
    out = df[["folioviv", "foliohog"]].copy()
    out["enigh_hog_jefatura_femenina"] = (df["sexo_jefe"] == 2).astype(int)
    out["enigh_hog_jefe_primaria_o_menos"] = (df["educa_jefe"] <= 4).astype(int)
    out["enigh_hog_jefe_profesional_mas"] = (df["educa_jefe"] >= 10).astype(int)
    out["enigh_hog_edad_jefe"] = df["edad_jefe"]
    out["enigh_hog_tamano"] = df["tot_integ"]
    out["enigh_hog_menores_share"] = df["menores"] / df["tot_integ"].replace(0, np.nan)
    out["enigh_hog_p65mas_share"] = df["p65mas"] / df["tot_integ"].replace(0, np.nan)
    out["enigh_hog_ocupados_por_integrante"] = df["ocupados"] / df["tot_integ"].replace(0, np.nan)
    out["enigh_hog_unipersonal"] = (df["tot_integ"] == 1).astype(int)
    acc_cols = [f"acc_alim{i}" for i in range(1, 7)]
    out["enigh_hog_inseguridad_alimentaria_any"] = df[acc_cols].eq(1).any(axis=1).astype(int)
    for col in acc_cols + ["telefono", "celular", "tv_paga", "conex_inte"]:
        out[f"enigh_hog_{col}"] = (df[col] == 1).astype(int)
    for col in [
        "num_auto", "num_moto", "num_bici", "num_radio", "num_tva",
        "num_tvd", "num_licua", "num_micro", "num_refri", "num_estuf",
        "num_lavad", "num_compu", "num_impre",
    ]:
        out[f"enigh_hog_{col}_gt0"] = (df[col] > 0).astype(int)
    return out


def build_persona() -> pd.DataFrame:
    cols = [
        "folioviv", "foliohog", "numren", "sexo", "edad", "disc_camin",
        "disc_ver", "disc_brazo", "disc_apren", "disc_oir", "disc_vest",
        "disc_habla", "disc_acti", "hablaind", "etnia", "alfabetism",
        "asis_esc", "nivelaprob", "segsoc", "pop_insabi", "diabetes",
        "pres_alta",
    ]
    df = pd.read_csv(POB, usecols=cols, low_memory=False)
    df = numeric(df, {"folioviv", "foliohog", "numren"})
    out = df[["folioviv", "foliohog", "numren"]].copy()
    out["enigh_pob_mujer"] = (df["sexo"] == 2).astype(int)
    out["enigh_pob_edad"] = df["edad"]
    out["enigh_pob_menor_15"] = (df["edad"] < 15).astype(int)
    out["enigh_pob_65mas"] = (df["edad"] >= 65).astype(int)
    disc_cols = [
        "disc_camin", "disc_ver", "disc_brazo", "disc_apren",
        "disc_oir", "disc_vest", "disc_habla", "disc_acti",
    ]
    out["enigh_pob_discapacidad_o_dificultad"] = df[disc_cols].isin([1, 2, 3]).any(axis=1).astype(int)
    out["enigh_pob_habla_indigena"] = (df["hablaind"] == 1).astype(int)
    out["enigh_pob_autoadscripcion_indigena"] = (df["etnia"] == 1).astype(int)
    out["enigh_pob_alfabeta"] = (df["alfabetism"] == 1).astype(int)
    out["enigh_pob_asiste_escuela"] = (df["asis_esc"] == 1).astype(int)
    out["enigh_pob_secundaria_mas"] = (df["nivelaprob"] >= 3).astype(int)
    out["enigh_pob_profesional_mas"] = (df["nivelaprob"] >= 7).astype(int)
    out["enigh_pob_con_segsoc"] = (df["segsoc"] == 1).astype(int)
    out["enigh_pob_pop_insabi"] = (df["pop_insabi"] == 1).astype(int)
    out["enigh_pob_diabetes"] = (df["diabetes"] == 1).astype(int)
    out["enigh_pob_presion_alta"] = (df["pres_alta"] == 1).astype(int)
    return out


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    target = pd.read_csv(
        CONEVAL,
        usecols=["folioviv", "foliohog", "numren", "factor", "ent", "ubica_geo", "pobreza"],
        low_memory=False,
    )
    target["cvegeo"] = zfill_geo(target["ubica_geo"])
    target["cve_ent"] = target["cvegeo"].str[:2]
    target = numeric(target, {"folioviv", "foliohog", "numren", "cvegeo", "cve_ent"})
    target = target.rename(columns={"factor": "factor_coneval", "pobreza": "target_pobreza"})

    df = target.merge(build_persona(), on=["folioviv", "foliohog", "numren"], how="left", validate="1:1")
    df = df.merge(build_hogar(), on=["folioviv", "foliohog"], how="left", validate="many_to_one")
    df = df.merge(build_vivienda(), on="folioviv", how="left", validate="many_to_one")

    satellite = pd.read_parquet(SATELLITE)
    satellite = satellite.drop(columns=[c for c in ["geo", "cve_ent", "cve_mun", "entidad", "municipio"] if c in satellite.columns])
    df = df.merge(satellite, on="cvegeo", how="left", validate="many_to_one")
    df = df.dropna(subset=["target_pobreza"]).reset_index(drop=True)
    df["target_pobreza"] = df["target_pobreza"].astype(int)

    df.to_parquet(OUT, index=False)
    df.to_csv(OUT.with_suffix(".csv"), index=False)

    summary = pd.DataFrame(
        {
            "metric": [
                "personas",
                "hogares",
                "municipios_enigh",
                "tasa_pobreza_no_ponderada",
                "features_enigh",
                "features_satelitales",
            ],
            "value": [
                len(df),
                df[["folioviv", "foliohog"]].drop_duplicates().shape[0],
                df["cvegeo"].nunique(),
                df["target_pobreza"].mean(),
                sum(c.startswith("enigh_") for c in df.columns),
                sum(c.startswith("wc_") or c.startswith("viirs_") for c in df.columns),
            ],
        }
    )
    summary.to_csv(OUT.parent / "enigh_coneval_poverty_microdata_2020_summary.csv", index=False)
    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns):,}")
    print(f"Households: {df[['folioviv', 'foliohog']].drop_duplicates().shape[0]:,}")
    print(f"Municipalities in ENIGH sample: {df['cvegeo'].nunique():,}")
    print(OUT)


if __name__ == "__main__":
    main()

