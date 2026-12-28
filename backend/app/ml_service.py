import joblib
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, IsolationForest
from sklearn.svm import SVR
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .config import MODEL_DIR, OUTPUT_DIR, TARGET
from .features import create_features, make_one_row

MODEL_FILES = {
    "Decision Tree": "decision_tree.joblib",
    "Random Forest": "random_forest.joblib",
    "SVR": "svr.joblib",
}

def train_models(df):
    X = create_features(df[TARGET])
    y = df[TARGET].copy()
    data = X.join(y.rename("target")).dropna()
    X, y = data.drop(columns=["target"]), data["target"]
    split = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]
    cv = TimeSeriesSplit(n_splits=3)

    models = {
        "Decision Tree": (
            DecisionTreeRegressor(random_state=42),
            {"max_depth": [8, 16], "min_samples_leaf": [2, 5]}
        ),
        "Random Forest": (
            RandomForestRegressor(random_state=42, n_jobs=-1),
            {"n_estimators": [80, 120], "max_depth": [12, None],
             "min_samples_leaf": [2]}
        ),
        "SVR": (
            Pipeline([("scaler", StandardScaler()), ("model", SVR())]),
            {"model__C": [1, 10], "model__epsilon": [0.1],
             "model__kernel": ["rbf"]}
        )
    }

    results = []
    for name, (estimator, params) in models.items():
        search = GridSearchCV(
            estimator, params, cv=cv, scoring="neg_mean_absolute_error",
            n_jobs=-1, refit=True
        )
        search.fit(X_train, y_train)
        pred = search.best_estimator_.predict(X_test)
        mse = mean_squared_error(y_test, pred)
        results.append({
            "model": name,
            "mae": float(mean_absolute_error(y_test, pred)),
            "mse": float(mse),
            "rmse": float(np.sqrt(mse)),
            "r2": float(r2_score(y_test, pred)),
            "best_parameters": str(search.best_params_)
        })
        joblib.dump(search.best_estimator_, MODEL_DIR / MODEL_FILES[name])

    result_df = pd.DataFrame(results).sort_values("rmse")
    result_df.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)
    actual = pd.DataFrame({"timestamp": y_test.index, "actual": y_test.values})
    for name, filename in MODEL_FILES.items():
        model = joblib.load(MODEL_DIR / filename)
        actual[name] = model.predict(X_test)
    actual.to_csv(OUTPUT_DIR / "actual_vs_predicted.csv", index=False)
    metadata = {
        "low": float(y_train.quantile(1/3)),
        "high": float(y_train.quantile(2/3)),
        "best_model": str(result_df.iloc[0]["model"]),
        "features": list(X.columns)
    }
    joblib.dump(metadata, MODEL_DIR / "metadata.joblib")
    return result_df.to_dict(orient="records"), metadata

def models_trained():
    return all((MODEL_DIR / f).exists() for f in MODEL_FILES.values())

def forecast(df, model_name, steps):
    path = MODEL_DIR / MODEL_FILES[model_name]
    if not path.exists():
        raise ValueError("Models are not trained. Call POST /api/train first.")
    model = joblib.load(path)
    history = df[TARGET].astype(float).tolist()
    times = pd.date_range(df.index[-1] + pd.Timedelta(minutes=15),
                          periods=steps, freq="15min")
    output = []
    for ts in times:
        row = make_one_row(history, ts)
        if row.isna().any(axis=None):
            raise ValueError("Not enough historical data for lag features.")
        value = max(0.0, float(model.predict(row)[0]))
        output.append({"timestamp": ts.isoformat(), "predicted_usage_kwh": value})
        history.append(value)
    return output

def anomaly_detection(df, contamination=0.015):
    data = df[["Usage_kWh"]].copy()
    detector = IsolationForest(
        n_estimators=200, contamination=contamination, random_state=42
    )
    data["flag"] = detector.fit_predict(data[["Usage_kWh"]])
    data["anomaly"] = data["flag"].eq(-1)
    data["timestamp"] = data.index
    return data.reset_index(drop=True).to_dict(orient="records")
