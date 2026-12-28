# Industrial Electricity Demand Forecasting — React + FastAPI

## Project contents
- `backend/`: FastAPI REST API, dataset handling, feature engineering, three regression models, forecasting, peak load classification and Isolation Forest anomaly detection.
- `frontend/`: React + Vite dashboard with charts, model training, forecasting, peak-load view, anomaly alerts and evaluation.
- `backend/data/Steel_industry_data.csv`: supplied dataset.

## Dataset facts
35,040 rows, 11 columns, 15-minute sampling across 2018. Target is `Usage_kWh`.
The data includes date, active usage, reactive power, CO2, power factors, NSM, WeekStatus, Day_of_week and Load_Type. It does not include voltage, current, weather, humidity or production hours; the application does not invent these values.

## Run backend (Terminal 1)
```powershell
cd backend
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload
```
API docs: http://127.0.0.1:8000/docs

## Run frontend (Terminal 2)
```powershell
cd frontend
npm install
npm run dev
```
Open http://localhost:5173

## Workflow
1. Open the dashboard.
2. Go to Model Training and click "Train and compare all models".
3. Wait for Decision Tree, Random Forest and SVR GridSearchCV to finish.
4. Go to Forecasting and choose algorithm and horizon.
5. Use Peak Load, Anomaly Detection and Model Evaluation pages.

## Forecast steps
- 24 hours = 96 intervals
- 7 days = 672 intervals
- 30 days = 2,880 intervals

## Method notes
- 80/20 chronological holdout split.
- TimeSeriesSplit within GridSearchCV.
- Metrics: MAE, MSE, RMSE, R².
- Forecasts recursively feed earlier predictions into later lag features.
- Peak thresholds are the lower and upper tertiles of training consumption.
- Isolation Forest flags unusual historical intervals.
- 30-day predictions are extrapolations from a single year of data and should be interpreted cautiously.
