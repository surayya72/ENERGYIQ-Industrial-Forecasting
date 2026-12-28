import numpy as np
import pandas as pd

LAGS = [1, 4, 96, 672]
ROLLS = [4, 96, 672]

def create_features(series):
    s = pd.Series(series, dtype=float)
    idx = s.index
    X = pd.DataFrame(index=idx)
    X["hour"] = idx.hour
    X["minute"] = idx.minute
    X["dayofweek"] = idx.dayofweek
    X["day"] = idx.day
    X["month"] = idx.month
    X["quarter"] = idx.quarter
    X["is_weekend"] = (idx.dayofweek >= 5).astype(int)
    X["time_sin"] = np.sin(2*np.pi*(idx.hour*60+idx.minute)/1440)
    X["time_cos"] = np.cos(2*np.pi*(idx.hour*60+idx.minute)/1440)
    for lag in LAGS:
        X[f"lag_{lag}"] = s.shift(lag)
    for w in ROLLS:
        X[f"rolling_mean_{w}"] = s.shift(1).rolling(w).mean()
        X[f"rolling_std_{w}"] = s.shift(1).rolling(w).std()
    return X.replace([np.inf, -np.inf], np.nan)

def make_one_row(history, timestamp):
    s = pd.Series(history, dtype=float)
    row = {
        "hour": timestamp.hour, "minute": timestamp.minute,
        "dayofweek": timestamp.dayofweek, "day": timestamp.day,
        "month": timestamp.month, "quarter": timestamp.quarter,
        "is_weekend": int(timestamp.dayofweek >= 5),
        "time_sin": np.sin(2*np.pi*(timestamp.hour*60+timestamp.minute)/1440),
        "time_cos": np.cos(2*np.pi*(timestamp.hour*60+timestamp.minute)/1440),
    }
    for lag in LAGS:
        row[f"lag_{lag}"] = float(s.iloc[-lag]) if len(s) >= lag else np.nan
    for w in ROLLS:
        vals = s.iloc[-w:]
        row[f"rolling_mean_{w}"] = float(vals.mean()) if len(vals) >= w else np.nan
        row[f"rolling_std_{w}"] = float(vals.std()) if len(vals) >= w else np.nan
    return pd.DataFrame([row])
