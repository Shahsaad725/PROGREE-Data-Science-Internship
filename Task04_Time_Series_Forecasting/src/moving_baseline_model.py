
import pandas as pd
import numpy as np

data = pd.read_csv("data/retail_sales.csv")

data["date"] = pd.to_datetime(data["date"])

data = data.sort_values("date").copy()

train_size = int(len(data) * 0.80)

train = data.iloc[:train_size].copy()
test = data.iloc[train_size:].copy()

window = 7

last_sales = train["sales"].tail(window).to_numpy()

predictions = []

for actual in test["sales"]:
    prediction = np.mean(last_sales)

    predictions.append(prediction)

    # Update historical sales
    last_sales = np.append(last_sales[1:], actual)

forecast = pd.DataFrame({
    "date": test["date"].values,
    "actual_sales": test["sales"].values,
    "predicted_sales": predictions
})

print("First 10 predictions:")
print(forecast.head(10))

actual = forecast["actual_sales"].to_numpy()
predicted = forecast["predicted_sales"].to_numpy()

errors = actual - predicted

mae = np.mean(np.abs(errors))
rmse = np.sqrt(np.mean(errors ** 2))

nonzero = actual != 0

mape = np.mean(
    np.abs(errors[nonzero] / actual[nonzero])
) * 100

print("\nMOVING AVERAGE MODEL EVALUATION")
print("===================================")
print("MAE:", mae)
print("RMSE:", rmse)
print("MAPE:", mape, "%")

print("\nMoving average forecasting completed!")
