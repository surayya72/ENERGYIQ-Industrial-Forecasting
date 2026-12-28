from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import pandas as pd

from .data_service import load_data, dataset_summary
from .ml_service import train_models, models_trained, forecast, anomaly_detection
from .config import OUTPUT_DIR

app = FastAPI(
    title="Industrial Electricity Forecasting API",
    description="Forecast industrial electricity usage, compare ML models, identify peak load and anomalies.",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ForecastRequest(BaseModel):
    model: str = "Random Forest"
    horizon: str = Field(default="24h", pattern="^(24h|7d|30d)$")

class AnomalyRequest(BaseModel):
    contamination: float = Field(default=0.015, gt=0.001, le=0.1)

def get_df():
    return load_data()

@app.get("/")
def root():
    return {"message": "Industrial Electricity Forecasting API is running", "docs": "/docs"}

@app.get("/api/summary")
def summary():
    try:
        df = get_df()
        result = dataset_summary(df)
        daily = df["Usage_kWh"].resample("D").sum()
        result["daily_history"] = [
            {"date": str(k.date()), "usage_kwh": float(v)} for k, v in daily.items()
        ]
        hourly = df["Usage_kWh"].groupby(df.index.hour).mean()
        result["hourly_profile"] = [
            {"hour": int(k), "average_usage_kwh": float(v)} for k, v in hourly.items()
        ]
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/eda")
def eda():
    df = get_df()
    daily = df["Usage_kWh"].resample("D").sum()
    weekly = df["Usage_kWh"].resample("W").sum()
    monthly = df["Usage_kWh"].resample("MS").sum()
    return {
        "daily": [{"date": str(k.date()), "usage_kwh": float(v)} for k, v in daily.items()],
        "weekly": [{"date": str(k.date()), "usage_kwh": float(v)} for k, v in weekly.items()],
        "monthly": [{"date": str(k.date()), "usage_kwh": float(v)} for k, v in monthly.items()]
    }

@app.post("/api/train")
def train():
    try:
        results, metadata = train_models(get_df())
        return {"message": "Training completed", "results": results, "metadata": metadata}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/models")
def model_results():
    path = OUTPUT_DIR / "model_comparison.csv"
    if not path.exists():
        return {"trained": False, "results": []}
    return {"trained": True, "results": pd.read_csv(path).to_dict(orient="records")}

@app.post("/api/forecast")
def create_forecast(request: ForecastRequest):
    try:
        steps = {"24h": 96, "7d": 672, "30d": 2880}[request.horizon]
        records = forecast(get_df(), request.model, steps)
        vals = [r["predicted_usage_kwh"] for r in records]
        metadata = None
        from .config import MODEL_DIR
        import joblib
        meta_path = MODEL_DIR / "metadata.joblib"
        if meta_path.exists():
            metadata = joblib.load(meta_path)
        low = metadata["low"] if metadata else 0
        high = metadata["high"] if metadata else float("inf")
        for r in records:
            v = r["predicted_usage_kwh"]
            r["demand_level"] = "Low" if v <= low else ("Medium" if v <= high else "High")
            r["is_peak"] = v > high
        peak = max(records, key=lambda x: x["predicted_usage_kwh"])
        return {
            "model": request.model, "horizon": request.horizon,
            "forecast": records,
            "summary": {
                "peak_usage_kwh": peak["predicted_usage_kwh"],
                "peak_timestamp": peak["timestamp"],
                "high_demand_intervals": sum(1 for x in records if x["is_peak"]),
                "average_forecast_kwh": sum(vals) / len(vals)
            }
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/api/anomalies")
def anomalies(request: AnomalyRequest):
    try:
        records = anomaly_detection(get_df(), request.contamination)
        flagged = [r for r in records if r["anomaly"]]
        return {"total_records": len(records), "anomaly_count": len(flagged), "anomalies": flagged}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/actual-vs-predicted")
def actual_vs_predicted():
    path = OUTPUT_DIR / "actual_vs_predicted.csv"
    if not path.exists():
        return {"trained": False, "records": []}
    data = pd.read_csv(path).tail(500)
    data["timestamp"] = data["timestamp"].astype(str)
    return {"trained": True, "records": data.to_dict(orient="records")}
