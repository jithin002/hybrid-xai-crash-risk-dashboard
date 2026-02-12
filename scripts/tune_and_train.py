"""
Tune hyperparameters with RandomizedSearchCV for classifiers and regressor,
train final models, save artifacts to models/, and append metrics to metrics_history.json.

Usage:
  python scripts/tune_and_train.py [--n-trials 20] [--seed 42]

This is a simple, local tuner to improve accuracy quickly.
"""
import argparse
import json
import numpy as np
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from scipy.stats import randint
from src.preprocess import preprocess_df
from src.pipeline import train_models, evaluate_and_save
from src.config import DEFAULT_MODELS
from src.data import simulate_crash_dataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--n-trials', type=int, default=20)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--test-size', type=float, default=0.3)
    args = parser.parse_args()

    rng = np.random.RandomState(args.seed)

    print('Generating synthetic data...')
    df = simulate_crash_dataset(n=5000, random_state=args.seed)

    feature_cols = ['speed','impact_angle','vehicle_type','occupant_age','occupant_seat','airbag','restraint','crash_location','structure_integrity','road_condition','speed_diff']
    X_enc, scaler = preprocess_df(df, feature_cols)
    y_sev = df['injury_severity']
    y_frac = df['fracture']
    y_cost = df['damage_cost']

    X_train, X_test, ysev_train, ysev_test, yfrac_train, yfrac_test, ycost_train, ycost_test = train_test_split(
        X_enc, y_sev, y_frac, y_cost, test_size=args.test_size, random_state=args.seed
    )

    # Define search spaces
    clf_param_dist = {
        'n_estimators': randint(50, 500),
        'max_depth': randint(4, 30),
        'max_features': ['auto', 'sqrt', 'log2', 0.5, 0.8],
        'min_samples_split': randint(2, 10),
        'class_weight': [None, 'balanced']
    }

    reg_param_dist = {
        'n_estimators': randint(50, 500),
        'max_depth': randint(4, 30),
        'max_features': ['auto', 'sqrt', 'log2', 0.5, 0.8],
        'min_samples_split': randint(2, 10)
    }

    print('Tuning injury severity classifier (this may take a while)...')
    base_clf = RandomForestClassifier(random_state=args.seed)
    clf_search = RandomizedSearchCV(base_clf, clf_param_dist, n_iter=args.n_trials, scoring='accuracy', cv=3, random_state=args.seed, n_jobs=-1)
    clf_search.fit(X_train, ysev_train)
    print('Best severity params:', clf_search.best_params_)

    print('Tuning fracture classifier...')
    base_clf2 = RandomForestClassifier(random_state=args.seed+1)
    clf2_search = RandomizedSearchCV(base_clf2, clf_param_dist, n_iter=args.n_trials, scoring='accuracy', cv=3, random_state=args.seed+1, n_jobs=-1)
    clf2_search.fit(X_train, yfrac_train)
    print('Best fracture params:', clf2_search.best_params_)

    print('Tuning cost regressor...')
    base_reg = RandomForestRegressor(random_state=args.seed+2)
    reg_search = RandomizedSearchCV(base_reg, reg_param_dist, n_iter=max(10, args.n_trials//2), scoring='neg_root_mean_squared_error', cv=3, random_state=args.seed+2, n_jobs=-1)
    reg_search.fit(X_train, ycost_train)
    print('Best regressor params:', reg_search.best_params_)

    # Build final tuned estimators
    clf_sev = clf_search.best_estimator_
    clf_frac = clf2_search.best_estimator_
    reg_cost = reg_search.best_estimator_

    # Fit on full training data (they are already fitted by RandomizedSearchCV on CV splits, but refit to ensure)
    clf_sev.fit(X_train, ysev_train)
    clf_frac.fit(X_train, yfrac_train)
    reg_cost.fit(X_train, ycost_train)

    params = {
        'seed': args.seed,
        'n_trials': args.n_trials,
        'sev_best': clf_search.best_params_,
        'frac_best': clf2_search.best_params_,
        'reg_best': reg_search.best_params_
    }

    metrics = evaluate_and_save(clf_sev, clf_frac, reg_cost, X_test, ysev_test, yfrac_test, ycost_test, DEFAULT_MODELS, params=params)
    print('Tuning complete. Metrics:')
    print(metrics)


if __name__ == '__main__':
    main()
