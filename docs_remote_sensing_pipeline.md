# Remote-Sensing Poverty Modeling Pipeline

Goal: predict municipal poverty rates in Mexico using compact 2020 remote-sensing features rather than downloading all Sentinel-2 imagery.

## Step 1. Export features from Earth Engine

### 1A. Upload municipal polygons as an Earth Engine asset

Upload this local file from the Earth Engine Code Editor Asset Manager:

`data/raw/mexico_municipios_2020_gee_upload.csv`

Use this exact asset ID:

`projects/arched-catwalk-331521/assets/mexico_municipios_2020`

In the upload dialog, the geometry column is named `geometry`. The table also
contains `cvegeo`, `cve_ent`, `cve_mun`, `entidad` and `municipio`.

The upload can take several minutes. Wait until the task finishes before
running the local downloader.

### 1B. Download remote-sensing features locally

Use:

`earthengine/export_municipal_remote_sensing_2020.js`

Before running it, upload the municipal 2020 geometries to Earth Engine as a table asset and set:

```javascript
var MUNICIPAL_ASSET = 'users/YOUR_USER/mexico_municipios_2020';
```

The asset must include `cvegeo` as a 5-character municipal key.

The script exports:

- Sentinel-2 2020 annual medians and percentiles.
- Sentinel-2 dry/rainy season medians.
- Dynamic World 2020 land-cover shares.
- VIIRS 2020 average night lights.

Output file expected locally:

`data/features/municipal_remote_sensing_2020.csv`

With the local service-account setup, prefer the Python downloader after the
municipal asset exists:

```bash
python3 src/earthengine/check_earthengine_connection.py
python3 src/earthengine/download_remote_sensing_features.py \
  --limit 5 \
  --modules dw viirs \
  --out data/features/municipal_remote_sensing_2020_smoke.csv
python3 src/earthengine/download_remote_sensing_features.py \
  --municipal-asset projects/arched-catwalk-331521/assets/mexico_municipios_2020
```

This writes both CSV and Parquet files directly into `data/features`.

The full `s2 dw viirs` run can be slow because Sentinel-2 composites are
computed on the fly. Use `--modules dw viirs` as a fast first baseline and run
Sentinel-2 separately when ready.

Fast baseline used in the first local iteration:

```bash
python3 src/earthengine/download_remote_sensing_features.py \
  --geometry-source bbox-index \
  --modules worldcover viirs \
  --scale 250 \
  --out data/features/municipal_remote_sensing_2020.csv
```

This uses municipal bounding boxes rather than exact polygons to avoid
problematic uploaded geometries and keep the first pass fast. Treat it as a
baseline, not the final spatial feature table.

## Step 2. Prepare local modeling table

```bash
python3 src/features/prepare_remote_sensing_features.py
```

Output:

`data/features/municipal_modeling_table_2020.parquet`

## Step 3. Train baselines

```bash
python3 src/models/train_poverty_model.py --split entity
python3 src/models/train_poverty_model.py --split random
```

Outputs:

- `models/pobreza_municipal_2020/*.joblib`
- `results/modeling/pobreza_municipal_2020/metrics_*.csv`
- `results/modeling/pobreza_municipal_2020/predictions_*.csv`

## Why this first

This is much lighter than downloading Sentinel-2 chips. It gives a strong tabular baseline. Once this works, embeddings from image chips should be judged by whether they improve the entity/spatial split metrics.
