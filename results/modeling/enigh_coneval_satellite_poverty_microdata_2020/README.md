# ENIGH vs ENIGH + satelite para pobreza CONEVAL 2020

Experimento de clasificacion binaria para predecir `target_pobreza` a nivel
persona. La etiqueta viene de la variable `pobreza` de CONEVAL; no se usan
variables de ingreso, salario, gasto ni otras dimensiones de CONEVAL como
predictores.

## Datos

- Input principal: `data/features/enigh_coneval_poverty_microdata_2020.parquet`
- Unidad: persona ENIGH 2020.
- Observaciones: 315,594 personas.
- Hogares: 89,001.
- Municipios observados: 1,090.
- Variables ENIGH no monetarias: 76.
- Variables satelitales: 60.

## Evaluacion

El split agrupa por hogar con `StratifiedGroupKFold`. Esto evita que personas del
mismo hogar aparezcan a la vez en train y test.

Los modelos se entrenan y evaluan con `factor_coneval`.

## Archivos

- `comparison_metrics_household_split.csv`: metricas ponderadas del test.
- `satellite_gain_by_model.csv`: ganancia de agregar satelite contra ENIGH sola.
- `predictions_household_split.csv`: predicciones del test para cada modelo.
- `feature_importance_best_combined.csv`: importancia del mejor modelo combinado.
- `entity_diagnostics_best_combined.csv`: diagnostico por entidad del mejor modelo combinado.
- `dataset_summary.csv`: resumen de muestra y split.

## Resultado principal

El mejor modelo fue `xgboost` con ENIGH + satelite:

- ROC AUC: 0.8698
- Average precision: 0.8492
- F1: 0.7552
- Log loss: 0.4475

Contra XGBoost con ENIGH sola, agregar satelite produjo:

- +0.0033 en ROC AUC
- +0.0050 en average precision
- +0.0025 en F1
- -0.0047 en log loss

La mejora existe, pero es moderada: la mayor parte de la senal predictiva viene
de las variables no monetarias de ENIGH; el satelite aporta contexto municipal.
