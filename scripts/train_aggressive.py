"""
Aggressive LightGBM training with higher capacity and tuned hyperparams.
"""
import argparse
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, mean_squared_error
import lightgbm as lgb
from src.preprocess import preprocess_df
from src.config import DEFAULT_MODELS
from src.data import simulate_crash_dataset
from src.persistence import save_model
import json
import os
from datetime import datetime


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--n_data', type=int, default=15000)
    args = parser.parse_args()

    print(f'Generating {args.n_data} synthetic crash records...')
    df = simulate_crash_dataset(n=args.n_data, random_state=args.seed)

    feature_cols = ['speed','impact_angle','vehicle_type','occupant_age','occupant_seat','airbag','restraint','crash_location','structure_integrity','road_condition','speed_diff']
    X_enc, scaler = preprocess_df(df, feature_cols)
    y_sev = df['injury_severity']
    y_frac = df['fracture']
    y_cost = df['damage_cost']

    X_train, X_test, ysev_train, ysev_test, yfrac_train, yfrac_test, ycost_train, ycost_test = train_test_split(
        X_enc, y_sev, y_frac, y_cost, test_size=0.3, random_state=args.seed, stratify=y_sev
    )

    print('Training aggressive LightGBM severity classifier...')
    clf_sev = lgb.LGBMClassifier(
        n_estimators=500,
        max_depth=15,
        num_leaves=50,
        learning_rate=0.1,
        min_child_samples=5,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=args.seed,
        verbose=-1,
        force_col_wise=True
    )
    clf_sev.fit(X_train, ysev_train)

    print('Training aggressive LightGBM fracture classifier...')
    clf_frac = lgb.LGBMClassifier(
        n_estimators=500,
        max_depth=15,
        num_leaves=50,
        learning_rate=0.1,
        min_child_samples=5,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=args.seed+1,
        verbose=-1,
        force_col_wise=True
    )
    clf_frac.fit(X_train, yfrac_train)

    print('Training aggressive LightGBM cost regressor...')
    reg_cost = lgb.LGBMRegressor(
        n_estimators=500,
        max_depth=15,
        num_leaves=50,
        learning_rate=0.1,
        min_child_samples=5,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=args.seed+2,
        verbose=-1,
        force_col_wise=True
    )
    reg_cost.fit(X_train, ycost_train)

    # Evaluate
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

    metrics = {
        'severity_accuracy': float(sev_acc),
        'fracture_accuracy': float(frac_acc),
        'cost_rmse': float(cost_rmse)
    }

    print(f'✓ Severity accuracy: {sev_acc:.4f}')
    print(f'✓ Fracture accuracy: {frac_acc:.4f}')
    print(f'✓ Cost RMSE: {cost_rmse:.2f}')

    # Save models
    print('\nSaving models...')
    os.makedirs(os.path.dirname(DEFAULT_MODELS['severity']), exist_ok=True)
    save_model(DEFAULT_MODELS['severity'], clf_sev)
    save_model(DEFAULT_MODELS['fracture'], clf_frac)
    save_model(DEFAULT_MODELS['cost'], reg_cost)

    # Append to metrics history
    history_path = os.path.join(os.path.dirname(DEFAULT_MODELS['severity']), 'metrics_history.json')
    entry = {
        'timestamp': datetime.utcnow().isoformat() + 'Z',
        'metrics': metrics,
        'params': {
            'seed': args.seed,
            'n_data': args.n_data,
            'algorithm': 'LightGBM-Aggressive',
            'n_estimators': 500,
            'max_depth': 15,
            'num_leaves': 50,
            'learning_rate': 0.1
        }
    }
    history = []
    if os.path.exists(history_path):
        try:
            with open(history_path, 'r') as f:
                history = json.load(f)
        except Exception:
            history = []
    history.append(entry)
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)

    # Save latest metrics
    metrics_path = os.path.join(os.path.dirname(DEFAULT_MODELS['severity']), 'metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)

    print('\n✓ All done. New metrics in models/metrics.json')
    print('Metrics:')
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()
