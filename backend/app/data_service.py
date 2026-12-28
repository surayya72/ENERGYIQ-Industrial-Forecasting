import pandas as pd
from .config import DATA_PATH, TARGET

def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    df["date"] = pd.to_datetime(df["date"], dayfirst=True, errors="coerce")
    df["Usage_kWh"] = pd.to_numeric(df["Usage_kWh"], errors="coerce")
    df = df.dropna(subset=["date", TARGET]).drop_duplicates("date")
    df = df.sort_values("date").set_index("date")
    full_index = pd.date_range(df.index.min(), df.index.max(), freq="15min")
    df = df.reindex(full_index)
    df.index.name = "date"
    df[TARGET] = df[TARGET].interpolate(method="time").ffill().bfill()
    for col in ["WeekStatus", "Day_of_week", "Load_Type"]:
        if col in df.columns:
            df[col] = df[col].ffill().bfill()
    return df

def dataset_summary(df):
    return {
        "records": int(len(df)),
        "columns": int(df.shape[1]),
        "start_date": str(df.index.min()),
        "end_date": str(df.index.max()),
        "missing_values_after_preprocessing": int(df.isna().sum().sum()),
        "average_usage_kwh": round(float(df[TARGET].mean()), 3),
        "maximum_usage_kwh": round(float(df[TARGET].max()), 3),
        "total_usage_kwh": round(float(df[TARGET].sum()), 3),
        "sampling_interval": "15 minutes",
        "available_columns": list(df.columns),
    }
