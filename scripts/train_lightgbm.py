"""
Train with LightGBM + class balancing + larger synthetic dataset for better accuracy.
LightGBM typically outperforms RandomForest on tabular data.

Usage:
  python scripts/train_lightgbm.py [--seed 42] [--n_data 15000]
"""
import argparse
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, mean_squared_error, classification_report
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
    parser.add_argument('--test_size', type=float, default=0.3)
    args = parser.parse_args()

    print(f'Generating {args.n_data} synthetic crash records...')
    df = simulate_crash_dataset(n=args.n_data, random_state=args.seed)

    feature_cols = ['speed','impact_angle','vehicle_type','occupant_age','occupant_seat','airbag','restraint','crash_location','structure_integrity','road_condition','speed_diff']
    X_enc, scaler = preprocess_df(df, feature_cols)
    y_sev = df['injury_severity']
    y_frac = df['fracture']
    y_cost = df['damage_cost']

    X_train, X_test, ysev_train, ysev_test, yfrac_train, yfrac_test, ycost_train, ycost_test = train_test_split(
        X_enc, y_sev, y_frac, y_cost, test_size=args.test_size, random_state=args.seed, stratify=y_sev
    )

    print('Training LightGBM severity classifier (with class weights)...')
    # Compute class weights for imbalanced multiclass
    unique, counts = np.unique(ysev_train, return_counts=True)
    class_weights = {cls: len(ysev_train) / (len(unique) * cnt) for cls, cnt in zip(unique, counts)}
    
    clf_sev = lgb.LGBMClassifier(
        n_estimators=300,
        max_depth=10,
        learning_rate=0.05,
        num_leaves=31,
        class_weight=class_weights,
        random_state=args.seed,
        verbose=-1
    )
    clf_sev.fit(X_train, ysev_train)

    print('Training LightGBM fracture classifier (with class weights)...')
    unique_frac, counts_frac = np.unique(yfrac_train, return_counts=True)
    class_weights_frac = {cls: len(yfrac_train) / (len(unique_frac) * cnt) for cls, cnt in zip(unique_frac, counts_frac)}
    
    clf_frac = lgb.LGBMClassifier(
        n_estimators=300,
        max_depth=10,
        learning_rate=0.05,
        num_leaves=31,
        class_weight=class_weights_frac,
        random_state=args.seed+1,
        verbose=-1
    )
    clf_frac.fit(X_train, yfrac_train)

    print('Training LightGBM cost regressor...')
    reg_cost = lgb.LGBMRegressor(
        n_estimators=300,
        max_depth=10,
        learning_rate=0.05,
        num_leaves=31,
        random_state=args.seed+2,
        verbose=-1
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

    print('Severity classification report:')
    print(classification_report(ysev_test, sev_pred))
    print(f'\nFracture accuracy: {frac_acc:.4f}')
    print(f'Cost RMSE: {cost_rmse:.2f}')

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
            'algorithm': 'LightGBM',
            'class_weighted': True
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

    print('\n✓ Training complete. Metrics saved to models/')
    print('Metrics:')
    print(metrics)


if __name__ == '__main__':
    main()
