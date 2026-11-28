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

## Why the CSV is not committed here

The file is not redistributed in this repository by default. The application
detects its absence and shows an explicit upload prompt rather than falling back
to fabricated data.
