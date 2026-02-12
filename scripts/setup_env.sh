#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(dirname "${BASH_SOURCE[0]}")/.."
python -m venv "$ROOT_DIR/venv"
source "$ROOT_DIR/venv/bin/activate"
python -m pip install --upgrade pip
if [ -f "$ROOT_DIR/requirements.txt" ]; then
  pip install -r "$ROOT_DIR/requirements.txt"
else
  pip install streamlit pandas numpy scikit-learn matplotlib shap joblib pillow flake8
fi

echo "Setup complete. Activate with: source venv/bin/activate"