# Hybrid XAI Crash Risk Dashboard (Demo)

Short single-file Streamlit demo that trains simple tree models on a synthetic crash dataset and shows global/local explainability (SHAP), a scenario simulator, an image-based damage score demo (optional), and a simple greedy counterfactual search.

This repo contains the app file:

- `Hybrid_XAI_Crash_Risk_Dashboard3.py` — main Streamlit app (synthetic dataset by default). Replace the synthetic data with a real CSV for production.

## Features

- Multitask predictions: injury severity (multiclass), fracture risk (binary), damage cost (regression)
- Global and local SHAP explanations (TreeExplainer)
- Interactive scenario simulator and stress testing grid
- Simple image-based damage score demo using a pretrained ResNet (optional, requires PyTorch)
- Optional MLflow logging (if `mlflow` is installed and enabled)

## Requirements (recommended)

- Python 3.9+ (3.10/3.11 recommended)
- A virtual environment (recommended)

Minimal Python packages (put these in `requirements.txt`):

```
streamlit
pandas
numpy
scikit-learn
matplotlib
shap
joblib
pillow
```

Optional packages for extra features:

```
mlflow            # logging experiments and artifacts
torch torchvision # image-based damage scoring demo (heavy)
```

## Setup (Windows / PowerShell)

Open PowerShell in the project folder and run:

```powershell
python -m venv venv
venv\Scripts\Activate
pip install -r requirements.txt
```

If you don't have a `requirements.txt`, install the minimal list manually, e.g.:

```powershell
pip install streamlit pandas numpy scikit-learn matplotlib shap joblib pillow
```

To add optional features:

```powershell
pip install mlflow
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu  # or follow https://pytorch.org for CUDA builds
```

## Run the app

From the project folder with the virtualenv active:

```powershell
streamlit run Hybrid_XAI_Crash_Risk_Dashboard3.py
```

### Automated setup (PowerShell)

A convenience script is provided to create/activate the virtual environment and install required (and optional) packages.

From the project `scripts/` folder run:

```powershell
cd scripts
./setup_env.ps1         # create venv and install requirements
./setup_env.ps1 -Optional  # also install optional packages like mlflow
./setup_env.ps1 -TorchCpu  # install CPU build of torch + torchvision (large)
```

The script will create `venv/` in the project root if it doesn't exist, upgrade `pip`, and install packages from `requirements.txt`. Use `-Force` to recreate the venv.

The app runs locally and opens in your default browser. Use the sidebar to adjust dataset size, train/re-train models, or upload a CSV.

## Example model evaluation (synthetic test set)

The following example metrics are typical outputs you can view in the app under "Model evaluation on test set" after training on the synthetic dataset. These numbers are illustrative — your results will vary depending on dataset size and random seed.

| Metric | Value (example) |
|---|---:|
| Injury severity (accuracy) | 0.71 |
| Fracture risk (accuracy) | 0.93 |
| Damage cost (RMSE, USD) | 1250.4 |

## Performance metrics — Expected vs Observed

The following tables show a simple target (expected) performance band for a baseline demo model, and an example observed outcome from a sample synthetic run (these are illustrative; your data and training configuration will change results).

**Expected (target) performance ranges**

| Metric | Target (baseline) |
|---|---:|
| Injury severity (accuracy) | 0.65 - 0.80 |
| Fracture risk (accuracy) | 0.85 - 0.95 |
| Damage cost (RMSE, USD) | 800 - 2000 |

**Observed (latest) outcome — tuned RandomForest**

| Metric | Latest value |
|---|---:|
| Injury severity (accuracy) | 0.688 |
| Fracture risk (accuracy) | 0.877 |
| Damage cost (RMSE, USD) | 841.6 |

Note: The expected ranges shown are aspirational baselines. Observed metrics reflect the synthetic dataset difficulty and model capacity. To improve accuracy further, consider real crash data (FARS, NASS/CDS) instead of synthetic simulation.

Tips:
- Use `scripts/train_local.py` to reproduce the example run and generate observed metrics saved in `models/`.
- Track experiments with MLflow (optional) to compare expected vs observed across many runs.


## Usage notes

- By default the app uses a synthetic dataset produced by `simulate_crash_dataset()` inside the app file. To use real data, click "Upload real dataset (CSV)" in the sidebar and upload a CSV that includes the expected feature columns (see `feature_cols` inside the script).
- If you enable MLflow, runs and artifacts will be saved according to your MLflow configuration.
- The image damage scoring demo is purely demonstrative and requires PyTorch; if PyTorch is not installed the app uses a random heuristic.

## Replacing synthetic data

Provide a CSV with at least the following columns (names used in the app):

```
speed, impact_angle, vehicle_type, occupant_age, occupant_seat, airbag, restraint, crash_location, structure_integrity, road_condition, speed_diff
```

The app expects `injury_severity`, `fracture`, and `damage_cost` as target columns when training on a real dataset.

## Troubleshooting

- If `streamlit` is not found, ensure your virtual environment is activated and `streamlit` is installed in that environment.
- PyTorch installation can be large and GPU-enabled builds require matching CUDA; follow the official instructions at https://pytorch.org.
- Node / npm are not required to run this Streamlit app.

## Development & Next steps

- Replace synthetic dataset with real crash records (FARS, NASS/CDS, or local data).
- Replace the greedy counterfactual with a production counterfactual library (DiCE, Alibi).
- Add model persistence, versioning and more robust MLflow tracking for production experiments.

## Project structure (recommended)

After the improvements, the repository includes a small `src/` package for reusable code, scripts, and a models folder for persisted artifacts:

- `src/` — helper modules: `pipeline.py`, `preprocess.py`, `persistence.py`, `explain.py`, `config.py`, `logger.py`
- `models/` — trained model artifacts (gitignored)
- `scripts/` — convenience scripts like `launch.ps1` and `train_local.py`
- `.github/workflows/` — CI for linting/import checks

This modular layout makes it easier to test, run training without the UI, and integrate CI/CD.

## Persisted metrics

After training, observed metrics are written to `models/metrics.json` (created by `src/pipeline.py`). Use this file to track model outcomes over repeated runs or load it into dashboards.

## Docker

A `Dockerfile` is included for quick containerized runs. Build and run with:

```bash
docker build -t hybrid-xai-demo .
docker run -p 8501:8501 hybrid-xai-demo
```

### Docker Compose (app + MLflow)

A `docker-compose.yml` is provided to run the Streamlit app alongside a local MLflow server (SQLite backend + local artifact folder).

Build and start both services:

```bash
docker-compose up --build
```

This will:
- Build the `app` image from the repo `Dockerfile` and expose the Streamlit UI on port `8501`.
- Build an `mlflow` image and start an MLflow tracking server on port `5000`.
- Mount the local `models/` folder into the app container and `mlflow_artifacts/` + `mlflow_db/` for MLflow persistence.

To stop and remove containers:

```bash
docker-compose down
```

Note: the MLflow service is optional — if you don't want to run MLflow in a container, you can omit the `mlflow` block or point `MLFLOW_TRACKING_URI` at a remote server.


---

If you want, I can also:
- Create a `requirements.txt` file with the minimal packages listed above.
- Add a small `launch.ps1` script to activate the venv and run the app.
- Commit files and create a GitHub repo scaffold.

Tell me which of those you'd like next.