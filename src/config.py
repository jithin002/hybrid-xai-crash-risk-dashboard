import os

ROOT = os.path.dirname(os.path.dirname(__file__))
MODELS_DIR = os.path.join(ROOT, 'models')
DEFAULT_MODELS = {
    'severity': os.path.join(MODELS_DIR, 'clf_sev.joblib'),
    'fracture': os.path.join(MODELS_DIR, 'clf_frac.joblib'),
    'cost': os.path.join(MODELS_DIR, 'reg_cost.joblib')
}

os.makedirs(MODELS_DIR, exist_ok=True)
