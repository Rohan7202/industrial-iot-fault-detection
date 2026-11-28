# Dataset

This application uses the **real** Kaggle dataset. No synthetic or surrogate
data is generated, bundled, or substituted at any point.

## Required file

```
data/industrial_fault_detection_data_1000.csv
```

Source: [Industrial IoT Fault Detection Dataset](https://www.kaggle.com/datasets/ziya07/industrial-iot-fault-detection-dataset)
by `ziya07` on Kaggle · License **CC0: Public Domain**.

## How to obtain it

```bash
# Requires a Kaggle API token at ~/.kaggle/kaggle.json
kaggle datasets download -d ziya07/industrial-iot-fault-detection-dataset -p data/ --unzip
```

Or download the CSV manually from the dataset page and place it here with the
filename shown above.

Alternatively, upload any CSV with the same schema through the **Dataset** tab
of the web application (held in memory for that server process only).

## Expected schema

1,000 rows, 7 columns:

| Column | Type | Notes |
|---|---|---|
| `DateTime` | timestamp | 1-minute cadence, 2023-03-10 |
| `Vibration (mm/s)` | float | ranges ~0.10 – 1.00 |
| `Temperature (°C)` | float | ranges ~50.26 – 129.95 |
| `Pressure (bar)` | float | ranges ~7.00 – 9.99 |
| `RMS Vibration` | float | **constant** `0.6016...` — zero variance |
| `Mean Temp` | float | **constant** `90.56...` — zero variance |
| `Fault Label` | int | `0` = No Fault, `1` = Bearing Fault, `2` = Overheating |

Column names are matched case- and symbol-insensitively, so
`Vibration (mm/s)`, `vibration`, and `Vibration (mm/s) ` all resolve.

## Label transformation

The project requires binary classification, so the three original labels are
mapped as follows:

| Original label | Original meaning | Binary label | Binary meaning |
|---|---|---|---|
| `0` | No Fault | `0` | Normal |
| `1` | Bearing Fault | `1` | Faulty |
| `2` | Overheating | `1` | Faulty |

Only original label `0` maps to Normal. Both fault modes collapse into Faulty,
so the model answers *"is the machine faulting?"* rather than *"which fault?"*.

## Constant features

`RMS Vibration` and `Mean Temp` hold a single value across all 1,000 rows. They
are detected programmatically (zero-variance test with a scale-aware tolerance),
reported in the UI and API, and **removed from model training before noise is
injected** — otherwise additive Gaussian noise would give them variance and
allow them back in as meaningless predictors.

## Committed on purpose

The CSV **is** committed to this repository so the deployed application loads it
automatically. The licence is CC0 (public domain), so redistribution is permitted.

At deploy time the Render build hook (`backend/scripts/build.py`) detects the file
and trains all 42 experiment cells into the image, so no manual upload is needed
after deployment. If the file is ever absent, the build still succeeds and the app
falls back to an explicit upload prompt rather than fabricated data.

## Verified contents

Verified against the committed file (MD5 `d33cba4a63901a148297d3f61a2d49da`):

| Check | Value |
|---|---|
| Rows x columns | 1000 x 7 |
| Timestamp column header | `Timestamp` (resolved by the alias map; not `DateTime`) |
| Original labels | 609 / 303 / 88 |
| Missing values | 0 |
| Duplicate rows | 0 |
| Constant features | `RMS Vibration` = 0.6016565374721807, `Mean Temp` = 90.56138441433629 |

### Note on signal content

The sensor columns are statistically independent of `Fault Label` (permutation
test p = 0.62; per-feature |correlation| < 0.03; all three features are
uniformly distributed with kurtosis ≈ −1.2). This is documented in the top-level
README under "Key finding". Models therefore sit at the majority-class baseline.
