
import pandas as pd
import numpy as np

from statsmodels.tsa.holtwinters import ExponentialSmoothing

# Load dataset
data = pd.read_csv("data/retail_sales.csv")

# Convert date column
data["date"] = pd.to_datetime(data["date"])

# Sort data chronologically
data = data.sort_values("date").copy()

# Train-test split
train_size = int(len(data) * 0.80)

train = data.iloc[:train_size].copy()
test = data.iloc[train_size:].copy()

# Build Holt-Winters model
model = ExponentialSmoothing(
    train["sales"],
    trend="add",
    seasonal="add",
    seasonal_periods=7,
    initialization_method="estimated"
)

# Fit the model
fitted_model = model.fit(
    optimized=True
)

# Forecast test period
predictions = fitted_model.forecast(
    len(test)
)

# Create prediction DataFrame
forecast = pd.DataFrame({
    "date": test["date"].values,
    "actual_sales": test["sales"].values,
    "predicted_sales": predictions.values
})

# Display results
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

# Display evaluation
print("\nHOLT-WINTERS MODEL EVALUATION")
print("===================================")
print("MAE:", mae)
print("RMSE:", rmse)
print("MAPE:", mape, "%")

print("\nHolt-Winters forecasting completed!")
