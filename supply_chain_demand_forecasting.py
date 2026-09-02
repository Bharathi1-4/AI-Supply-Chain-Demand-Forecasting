"""
SUPPLY CHAIN DEMAND FORECASTING USING MACHINE LEARNING
Single-file project

Install requirements:
    pip install pandas numpy matplotlib scikit-learn

Run:
    python supply_chain_demand_forecasting.py

Optional:
Place a file named sales_data.csv in the same folder with columns:
date,sales
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


# -------------------------------------------------
# 1. LOAD DATA
# -------------------------------------------------
def create_sample_data():
    """Creates sample retail sales data when no CSV is available."""
    np.random.seed(42)
    dates = pd.date_range("2025-01-01", periods=365, freq="D")

    trend = np.linspace(80, 120, len(dates))
    weekly_pattern = 15 * np.sin(np.arange(len(dates)) * 2 * np.pi / 7)
    monthly_pattern = 10 * np.sin(np.arange(len(dates)) * 2 * np.pi / 30)
    noise = np.random.normal(0, 8, len(dates))

    sales = np.maximum(
        10, trend + weekly_pattern + monthly_pattern + noise
    ).round(0)

    return pd.DataFrame({"date": dates, "sales": sales})


if os.path.exists("sales_data.csv"):
    df = pd.read_csv("sales_data.csv")
    df.columns = [c.strip().lower() for c in df.columns]

    if "date" not in df.columns or "sales" not in df.columns:
        raise ValueError("CSV must contain 'date' and 'sales' columns.")

    df["date"] = pd.to_datetime(df["date"])
    df["sales"] = pd.to_numeric(df["sales"], errors="coerce")
    df = df.dropna(subset=["date", "sales"]).sort_values("date")
    print("Loaded sales_data.csv")
else:
    df = create_sample_data()
    print("sales_data.csv not found. Using generated sample data.")


# -------------------------------------------------
# 2. FEATURE ENGINEERING
# -------------------------------------------------
df["day_of_week"] = df["date"].dt.dayofweek
df["month"] = df["date"].dt.month
df["day"] = df["date"].dt.day

df["lag_1"] = df["sales"].shift(1)
df["lag_7"] = df["sales"].shift(7)
df["rolling_mean_7"] = df["sales"].shift(1).rolling(7).mean()

df = df.dropna().reset_index(drop=True)

features = [
    "day_of_week",
    "month",
    "day",
    "lag_1",
    "lag_7",
    "rolling_mean_7",
]

X = df[features]
y = df["sales"]


# -------------------------------------------------
# 3. TRAIN / TEST SPLIT
# -------------------------------------------------
split = int(len(df) * 0.8)

X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]


# -------------------------------------------------
# 4. TRAIN MODEL
# -------------------------------------------------
model = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)
predictions = model.predict(X_test)


# -------------------------------------------------
# 5. MODEL EVALUATION
# -------------------------------------------------
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))

wmape = (
    np.sum(np.abs(y_test.values - predictions))
    / np.sum(np.abs(y_test.values))
) * 100

print("\nMODEL PERFORMANCE")
print("-" * 35)
print(f"MAE   : {mae:.2f}")
print(f"RMSE  : {rmse:.2f}")
print(f"WMAPE : {wmape:.2f}%")


# -------------------------------------------------
# 6. FUTURE DEMAND FORECAST (NEXT 7 DAYS)
# -------------------------------------------------
history = df.copy()
future_predictions = []

for i in range(7):
    next_date = history["date"].iloc[-1] + pd.Timedelta(days=1)

    lag_1 = history["sales"].iloc[-1]
    lag_7 = history["sales"].iloc[-7]
    rolling_mean_7 = history["sales"].iloc[-7:].mean()

    future_row = pd.DataFrame([{
        "day_of_week": next_date.dayofweek,
        "month": next_date.month,
        "day": next_date.day,
        "lag_1": lag_1,
        "lag_7": lag_7,
        "rolling_mean_7": rolling_mean_7,
    }])

    forecast = float(model.predict(future_row[features])[0])
    forecast = max(0, forecast)

    future_predictions.append({
        "date": next_date,
        "predicted_demand": round(forecast, 2)
    })

    history.loc[len(history)] = {
        "date": next_date,
        "sales": forecast,
        "day_of_week": next_date.dayofweek,
        "month": next_date.month,
        "day": next_date.day,
        "lag_1": lag_1,
        "lag_7": lag_7,
        "rolling_mean_7": rolling_mean_7,
    }

forecast_df = pd.DataFrame(future_predictions)

print("\nNEXT 7 DAYS DEMAND FORECAST")
print("-" * 35)
print(forecast_df.to_string(index=False))

forecast_df.to_csv("demand_forecast_results.csv", index=False)
print("\nResults saved as demand_forecast_results.csv")


# -------------------------------------------------
# 7. VISUALIZATION
# -------------------------------------------------
plt.figure(figsize=(10, 5))

plt.plot(
    df["date"].iloc[-60:],
    df["sales"].iloc[-60:],
    label="Historical Sales"
)

plt.plot(
    forecast_df["date"],
    forecast_df["predicted_demand"],
    marker="o",
    label="Predicted Demand"
)

plt.title("Supply Chain Demand Forecasting")
plt.xlabel("Date")
plt.ylabel("Demand / Sales")
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig("demand_forecast_graph.png", dpi=150)
plt.show()

print("Graph saved as demand_forecast_graph.png")
