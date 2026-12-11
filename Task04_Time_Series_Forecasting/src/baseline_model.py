
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error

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

# Naive forecasting
last_sales = train["sales"].iloc[-1]

predictions = np.repeat(
    last_sales,
    len(test)
)

# Create prediction DataFrame
forecast = pd.DataFrame({
    "date": test["date"].values,
    "actual_sales": test["sales"].values,
    "predicted_sales": predictions
})

# Display results
print("Last training sales:", last_sales)

print("\nFirst 10 predictions:")
print(forecast.head(10))

print("\nBaseline forecasting completed!")

actual = forecast["actual_sales"]
predicted = forecast["predicted_sales"]
errors = actual - predicted

# Calculate MAE
mae = mean_absolute_error(actual, predicted)

# Calculate RMSE
rmse = np.sqrt(mean_squared_error(actual, predicted))

# Calculate MAPE
nonzero = actual != 0

mape = np.mean(
    np.abs(errors[nonzero] / actual[nonzero])
) * 100
print("\nMODEL EVALUATION")
print("=" * 35)

print("MAE:", mae)
print("RMSE:", rmse)
print("MAPE:", mape, "%")

print("\nModel evaluation completed!")