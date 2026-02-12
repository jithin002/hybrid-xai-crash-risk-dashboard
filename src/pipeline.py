from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, mean_squared_error, classification_report
from .persistence import save_model
from typing import Tuple
import os
import json
from .config import MODELS_DIR


def train_models(X_train, ysev_train, yfrac_train, ycost_train, max_depth=8, n_estimators=100, seed=42):
    clf_sev = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=seed)
    clf_sev.fit(X_train, ysev_train)

    clf_frac = RandomForestClassifier(n_estimators=max(50, n_estimators//2), max_depth=max(6, max_depth//2), random_state=seed+1)
    clf_frac.fit(X_train, yfrac_train)

    reg_cost = RandomForestRegressor(n_estimators=n_estimators, max_depth=max_depth, random_state=seed+2)
    reg_cost.fit(X_train, ycost_train)

    return clf_sev, clf_frac, reg_cost


def evaluate_and_save(clf_sev, clf_frac, reg_cost, X_test, ysev_test, yfrac_test, ycost_test, paths: dict, params: dict = None):
    sev_pred = clf_sev.predict(X_test)
    frac_pred = clf_frac.predict(X_test)
    cost_pred = reg_cost.predict(X_test)

    sev_acc = accuracy_score(ysev_test, sev_pred)
    frac_acc = accuracy_score(yfrac_test, frac_pred)
    try:
        cost_rmse = mean_squared_error(ycost_test, cost_pred, squared=False)
    except TypeError:
        cost_rmse = mean_squared_error(ycost_test, cost_pred)
        cost_rmse = cost_rmse ** 0.5

    # Save models
    os.makedirs(os.path.dirname(paths['severity']), exist_ok=True)
    save_model(paths['severity'], clf_sev)
    save_model(paths['fracture'], clf_frac)
    save_model(paths['cost'], reg_cost)

    metrics = {
        'severity_accuracy': float(sev_acc),
        'fracture_accuracy': float(frac_acc),
        'cost_rmse': float(cost_rmse)
    }
    # persist metrics.json for tracking (latest)
    try:
        os.makedirs(MODELS_DIR, exist_ok=True)
        metrics_path = os.path.join(MODELS_DIR, 'metrics.json')
        with open(metrics_path, 'w', encoding='utf-8') as f:
            json.dump(metrics, f, indent=2)
    except Exception:
        pass

    # append to metrics history with timestamp and params
    try:
        history_path = os.path.join(MODELS_DIR, 'metrics_history.json')
        entry = {
            'timestamp': __import__('datetime').datetime.utcnow().isoformat() + 'Z',
            'metrics': metrics,
            'params': params or {}
        }
        history = []
        if os.path.exists(history_path):
            try:
                with open(history_path, 'r', encoding='utf-8') as f:
                    history = json.load(f)
            except Exception:
                history = []
        history.append(entry)
        with open(history_path, 'w', encoding='utf-8') as f:
            json.dump(history, f, indent=2)
    except Exception:
        pass

    return metrics
