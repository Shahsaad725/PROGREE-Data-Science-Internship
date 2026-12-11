
import pandas as pd
import numpy as np

from statsmodels.tsa.holtwinters import Holt

data = pd.read_csv("data/retail_sales.csv")

data["date"] = pd.to_datetime(data["date"])

data = data.sort_values("date").copy()

train_size = int(len(data) * 0.80)

train = data.iloc[:train_size].copy()
test = data.iloc[train_size:].copy()

# Build Holt's Linear Trend model
model = Holt(
    train["sales"],
    initialization_method="estimated"
)

# Fit the model
fitted_model = model.fit(
    optimized=True
)

predictions = fitted_model.forecast(
    len(test)
)

# Create prediction DataFrame
forecast = pd.DataFrame({
    "date": test["date"].values,
    "actual_sales": test["sales"].values,
    "predicted_sales": predictions.values
})

print("First 10 predictions:")
print(forecast.head(10))

# Model evaluation
actual = forecast["actual_sales"].to_numpy()
predicted = forecast["predicted_sales"].to_numpy()

errors = actual - predicted

mae = np.mean(np.abs(errors))
rmse = np.sqrt(np.mean(errors ** 2))

nonzero = actual != 0

mape = np.mean(
    np.abs(errors[nonzero] / actual[nonzero])
) * 100

print("\nHOLT'S LINEAR TREND MODEL EVALUATION")
print("===================================")
print("MAE:", mae)
print("RMSE:", rmse)
print("MAPE:", mape, "%")

print("\nHolt's forecasting completed!")
