# Fault Detection in Industrial Sensor Data Under Different Noise Levels

A production-ready machine learning web application that classifies industrial
IoT sensor readings as **Normal** or **Faulty**, and quantifies how six different
classifiers degrade as Gaussian noise is injected into the sensor data.

- **Backend** — Python, FastAPI, scikit-learn, pandas, NumPy
- **Frontend** — React, Vite, Tailwind CSS, Recharts
- **Deployment** — [Render.com](https://render.com) (Static Site + Web Service)

---

## Headline design

| Aspect | Decision |
|---|---|
| Dataset | [Industrial IoT Fault Detection Dataset](https://www.kaggle.com/datasets/ziya07/industrial-iot-fault-detection-dataset) (Kaggle, CC0) — **real data only, no synthetic substitution** |
| Task | Binary classification: **0 = Normal**, **1 = Faulty** |
| Label mapping | Original `0 → 0` (Normal); original `1` and `2` → `1` (Faulty) |
| Split | Stratified 80:20, `random_state=42`, shared by every experiment |
| Models | 6: Logistic Regression, SVM linear, SVM poly d=2, SVM poly d=3, Decision Tree, Random Forest |
| Noise levels | 4: `σ = 0`, `0.1`, `0.2`, `0.3` (Gaussian, standardised feature space) |
| Experiment grid | **42 cells** = 24 matched (6 × 4) + 18 robustness (6 × 3) |
| Metrics | Accuracy, Precision, Recall, F1, ROC-AUC, confusion matrix |

## Dataset setup

The real CSV is **not** committed to this repository. The app detects its absence
and shows an explicit upload prompt instead of substituting fabricated data.

```bash
# Requires ~/.kaggle/kaggle.json
kaggle datasets download -d ziya07/industrial-iot-fault-detection-dataset -p data/ --unzip
```

Expected path: `data/industrial_fault_detection_data_1000.csv`
Details, schema and label mapping: [`data/README.md`](data/README.md).

Alternatively, upload any CSV with the same schema from the **Dataset** tab.

## Label transformation (documented requirement)

| Original label | Original meaning | Binary label | Binary meaning |
|---|---|---|---|
| `0` | No Fault | `0` | **Normal** |
| `1` | Bearing Fault | `1` | **Faulty** |
| `2` | Overheating | `1` | **Faulty** |

Only original label `0` becomes Normal. Both fault modes collapse into Faulty, so
a positive prediction means *"this machine is faulting"* and no longer
distinguishes bearing faults from overheating. This is enforced in one place
(`backend/app/config.py::LABEL_MAP`) and surfaced in the UI and API responses.

## Constant features

`RMS Vibration` (constant `0.6016…`) and `Mean Temp` (constant `90.56…`) have
**zero variance** across all 1,000 rows and therefore carry no information.

They are:

1. detected programmatically with a scale-aware tolerance (a strict `std == 0`
   test is fragile — float summation order changes after a row split),
2. reported in the API and UI, and
3. **removed from training before noise is injected**.

Point 3 matters: `VarianceThreshold` fitted *after* adding noise would see
non-zero variance in a constant column and silently let it back in as a
meaningless predictor. This was caught by the test suite and fixed.

## Experimental protocol

**Arm A — matched (24 cells).** Each model is trained on data corrupted at `σ` and
evaluated on a separately corrupted test split at the same `σ`. The clean
baseline is `σ = 0`.

**Arm B — robustness (18 cells).** Each model is trained at `σ = 0` only and
evaluated on test data corrupted at `σ ∈ {0.1, 0.2, 0.3}`. These reuse the
clean-trained estimators, so no refitting occurs and no new randomness enters.

**Leakage control.** `VarianceThreshold → StandardScaler → estimator` lives inside
a scikit-learn `Pipeline`, so scaling statistics are fitted on that cell's
training data only.

**Noise model.** Gaussian noise is added in standardised feature space: each
sensor is z-scored with training-split statistics, `N(0, σ²)` is added, and the
values are mapped back to physical units. `σ` is therefore in training-set
standard deviations and affects every sensor equally.

> Raw-unit noise would be meaningless here: vibration spans ~0.1–1.0 mm/s while
> temperature spans ~50–130 °C, so `σ = 0.3` in raw units would obliterate the
> vibration channel while barely perturbing temperature.

Noise realisations are seeded per `(σ, split)` and **reused across all six
models**, so differences between models reflect the estimators, not luck in the
noise draw.

## Local development

```bash
# --- Backend ---
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt

python -m app.train                    # from backend/ ; writes artifacts/
uvicorn app.main:app --reload --port 8000   # from backend/

# --- Frontend ---
cd frontend
npm ci
npm run dev      # http://localhost:5173, proxies /api to :8000
```

Run the tests (uses a synthetic fixture only — never the real dataset):

```bash
cd backend && pytest -q
```

## API

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/health` | Liveness + dataset/results state |
| `GET` | `/api/dataset/summary` | Shape, label counts, feature stats, constant features |
| `POST` | `/api/dataset/upload` | Upload a CSV (multipart) |
| `POST` | `/api/dataset/reset` | Revert to the bundled file |
| `GET` | `/api/models` | The six classifiers |
| `GET` | `/api/experiment/results` | All cells (filterable by `arm`, `model`, `sigma`) |
| `GET` | `/api/experiment/curves` | Recharts-ready series, both arms |
| `GET` | `/api/experiment/leaderboard` | Rankings per σ and overall |
| `GET` | `/api/experiment/degradation` | Metric drop, clean → σ=0.3 |
| `POST` | `/api/experiment/run` | Retrain all 42 cells |
| `POST` | `/api/predict` | Classify one reading (model + σ selectable) |

Interactive docs at `/docs`.

## Deploying to Render

`render.yaml` declares both services as a Blueprint.

1. **Push the repo** to GitHub.
2. **Dashboard → New → Blueprint**, select the repo, apply.
3. Wait for `fault-detection-api` to deploy, then copy its URL
   (e.g. `https://fault-detection-api.onrender.com`).
4. On `fault-detection-frontend`, set the **build-time** env var
   `VITE_API_BASE_URL` to that API URL, then redeploy the static site.
5. On `fault-detection-api`, set `ALLOWED_ORIGINS` to the static site origin
   (e.g. `https://fault-detection-frontend.onrender.com`).

### Manual setup (if not using the Blueprint)

**Web Service**
- Root directory: `.`
- Build: `pip install -r requirements.txt && python backend/scripts/build.py`
- Start: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
- Env: `PYTHON_VERSION=3.11.2`, `PYTHONPATH=backend`, `ALLOWED_ORIGINS=<static site origin>`

**Static Site**
- Root directory: `frontend`
- Build: `npm ci && npm run build`
- Publish: `dist`
- Env: `VITE_API_BASE_URL=<web service url>`
- Rewrite: `/*` → `/index.html`

### Deployment caveats

- `VITE_API_BASE_URL` is baked in **at build time**. Changing it requires a
  redeploy of the static site, not just an env restart.
- Free Render web services sleep after inactivity; the first request can take
  ~30–60 s. The UI shows a clear "could not reach the API" message with a retry.
- The build hook (`backend/scripts/build.py`) exits `0` when the dataset is
  absent so the deploy succeeds in the `dataset_missing` state. Genuine schema
  errors still fail the build.
- Uploaded CSVs live in process memory and are cleared on restart.

## Repository layout

```
backend/
  app/
    config.py            all constants: noise levels, model registry, label map
    schema.py            column aliases, validation, constant-feature detection
    main.py              FastAPI app + CORS
    train.py             CLI: train all 42 cells
    fixtures.py          synthetic data for TESTS ONLY (never used by the app)
    ml/
      models.py          the six classifiers
      noise.py           standardised-space Gaussian noise
      evaluate.py        binary metrics + confusion matrices
      experiment.py      the 42-cell runner
      inference.py       single-reading prediction
    routers/             dataset, experiment, models, predict
    services/            in-memory state, derived analysis views
  scripts/build.py       Render build hook
  tests/test_app.py      25 tests
frontend/
  src/
    App.jsx              shell, tabs, data loading
    pages/               Overview, Models, Predict, Dataset, Methodology
    components/          ui primitives, Recharts charts, confusion matrix
    lib/                 api client, formatting, constants
data/README.md           dataset schema + acquisition instructions
render.yaml              Blueprint for both services
```

## Notes on scikit-learn 1.9

`SVC(probability=True)` is deprecated (removal in 1.11). The SVCs here use
`CalibratedClassifierCV(SVC(...), ensemble=False, cv=5)`, which yields identical
probabilities while staying on the supported API. Versions are pinned in
`requirements.txt` so local and Render environments match.
