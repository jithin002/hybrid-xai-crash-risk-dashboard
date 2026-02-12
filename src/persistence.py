import joblib
import os


def save_model(path, model):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)


def load_model(path):
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return joblib.load(path)
