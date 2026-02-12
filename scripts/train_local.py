"""
Simple CLI to train models using the existing app's synthetic dataset or a CSV.
Run: python scripts/train_local.py [--csv path/to/data.csv]
"""
import argparse
import os
from src.pipeline import train_models, evaluate_and_save
from src.config import DEFAULT_MODELS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', type=str, help='Optional CSV path to load data')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--n_estimators', type=int, default=100)
    parser.add_argument('--max_depth', type=int, default=8)
    args = parser.parse_args()

    if args.csv:
        import pandas as pd
        df = pd.read_csv(args.csv)
    else:
        # use the simulator from src.data to avoid importing the Streamlit app
        from src.data import simulate_crash_dataset
        df = simulate_crash_dataset(n=3000, random_state=args.seed)

    feature_cols = ['speed','impact_angle','vehicle_type','occupant_age','occupant_seat','airbag','restraint','crash_location','structure_integrity','road_condition','speed_diff']
    X = df[feature_cols]
    y_sev = df['injury_severity']
    y_frac = df['fracture']
    y_cost = df['damage_cost']

    # Minimal preprocessing similar to app
    from src.preprocess import preprocess_df
    X_enc, scaler = preprocess_df(df, feature_cols)

    from sklearn.model_selection import train_test_split
    X_train, X_test, ysev_train, ysev_test, yfrac_train, yfrac_test, ycost_train, ycost_test = train_test_split(
        X_enc, y_sev, y_frac, y_cost, train_size=0.7, random_state=args.seed
    )

    clf_sev, clf_frac, reg_cost = train_models(X_train, ysev_train, yfrac_train, ycost_train, max_depth=args.max_depth, n_estimators=args.n_estimators, seed=args.seed)

    params = {'seed': args.seed, 'n_estimators': args.n_estimators, 'max_depth': args.max_depth}
    metrics = evaluate_and_save(clf_sev, clf_frac, reg_cost, X_test, ysev_test, yfrac_test, ycost_test, DEFAULT_MODELS, params=params)
    print('Training complete. Metrics:')
    print(metrics)


if __name__ == '__main__':
    main()
