import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler


def preprocess_df(df, feature_cols, scaler=None):
    X = df[feature_cols]
    X_enc = pd.get_dummies(X.astype({
        'vehicle_type':'category',
        'occupant_seat':'category',
        'crash_location':'category',
        'road_condition':'category'
    }), drop_first=True)

    numeric_cols = X_enc.select_dtypes(include=['float','int']).columns
    if scaler is None:
        scaler = StandardScaler()
        X_enc[numeric_cols] = scaler.fit_transform(X_enc[numeric_cols])
    else:
        X_enc[numeric_cols] = scaler.transform(X_enc[numeric_cols])

    return X_enc, scaler
