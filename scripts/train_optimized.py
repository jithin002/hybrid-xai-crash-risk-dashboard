"""
Optimized training: smaller dataset (5k), better hyperparams, focus on accuracy.
Uses RandomForest with tuned parameters specifically for improving severity classification.
"""
import argparse
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, mean_squared_error, classification_report
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from src.preprocess import preprocess_df
from src.config import DEFAULT_MODELS
from src.data import simulate_crash_dataset
from src.persistence import save_model
import json
import os
from datetime import datetime


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=99)
    parser.add_argument('--n_data', type=int, default=5000)
    args = parser.parse_args()

    print(f'Generating {args.n_data} synthetic crash records (smaller dataset for better generalization)...')
    df = simulate_crash_dataset(n=args.n_data, random_state=args.seed)

    feature_cols = ['speed','impact_angle','vehicle_type','occupant_age','occupant_seat','airbag','restraint','crash_location','structure_integrity','road_condition','speed_diff']
    X_enc, scaler = preprocess_df(df, feature_cols)
    y_sev = df['injury_severity']
    y_frac = df['fracture']
    y_cost = df['damage_cost']

    # Stratified split to ensure class balance
    X_train, X_test, ysev_train, ysev_test, yfrac_train, yfrac_test, ycost_train, ycost_test = train_test_split(
        X_enc, y_sev, y_frac, y_cost, test_size=0.25, random_state=args.seed, stratify=y_sev
    )

    print('Training optimized RandomForest severity classifier (focused on accuracy)...')
    # Tuned params: moderate depth to avoid overfitting, balanced leaf splits
    clf_sev = RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        min_samples_split=8,
        min_samples_leaf=4,
        max_features='sqrt',
        bootstrap=True,
        class_weight='balanced',  # weight minority classes
        random_state=args.seed,
        n_jobs=-1
    )
    clf_sev.fit(X_train, ysev_train)
    
    # Cross-val score for diagnostic
    cv_scores = cross_val_score(clf_sev, X_train, ysev_train, cv=5, scoring='accuracy')
    print(f'  Cross-validation accuracy (severity): {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})')

    print('Training optimized RandomForest fracture classifier...')
    clf_frac = RandomForestClassifier(
        n_estimators=200,
        max_depth=7,
        min_samples_split=8,
        min_samples_leaf=4,
        max_features='sqrt',
        bootstrap=True,
        class_weight='balanced',
        random_state=args.seed+1,
        n_jobs=-1
    )
    clf_frac.fit(X_train, yfrac_train)
    
    cv_scores_frac = cross_val_score(clf_frac, X_train, yfrac_train, cv=5, scoring='accuracy')
    print(f'  Cross-validation accuracy (fracture): {cv_scores_frac.mean():.4f} (+/- {cv_scores_frac.std():.4f})')

    print('Training optimized RandomForest cost regressor...')
    reg_cost = RandomForestRegressor(
        n_estimators=200,
        max_depth=8,
        min_samples_split=8,
        min_samples_leaf=4,
        max_features='sqrt',
        bootstrap=True,
        random_state=args.seed+2,
        n_jobs=-1
    )
    reg_cost.fit(X_train, ycost_train)

    # Evaluate on test set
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

    print('\n=== TEST SET RESULTS ===')
    print(f'✓ Severity accuracy: {sev_acc:.4f}')
    print(f'✓ Fracture accuracy: {frac_acc:.4f}')
    print(f'✓ Cost RMSE: {cost_rmse:.2f}')
    
    print('\nSeverity classification report:')
    print(classification_report(ysev_test, sev_pred))

    # Save models
    print('Saving models...')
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
            'algorithm': 'RandomForest-Optimized',
            'n_estimators': 200,
            'max_depth': 8,
            'class_weight': 'balanced',
            'cv_accuracy_sev': float(cv_scores.mean()),
            'cv_accuracy_frac': float(cv_scores_frac.mean())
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

    print('\n✓ Training complete. Models and metrics saved.')
    return metrics


if __name__ == '__main__':
    main()
