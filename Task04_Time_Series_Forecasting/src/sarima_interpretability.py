
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.graphics.tsaplots import plot_acf

warnings.filterwarnings("ignore")


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR, "results", "sarima_daily_data.csv"
)

RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

print("SARIMA INTERPRETABILITY DASHBOARD")
print("-----------------------------------------")



data = pd.read_csv(DATA_PATH)

data["date"] = pd.to_datetime(data["date"])
data = data.sort_values("date")
data = data.set_index("date")

sales = data["sales"].astype(float).asfreq("D")

print("Dataset loaded:", len(sales), "observations")



split = int(len(sales) * 0.80)

train = sales.iloc[:split]
test = sales.iloc[split:]

print("Training observations:", len(train))
print("Testing observations:", len(test))



print("\nFitting selected SARIMA model...")

model = SARIMAX(
    train,
    order=(1, 0, 1),
    seasonal_order=(1, 0, 1, 7),
    enforce_stationarity=False,
    enforce_invertibility=False
)

fitted = model.fit(disp=False, maxiter=100)

forecast_result = fitted.get_forecast(
    steps=len(test)
)

forecast = forecast_result.predicted_mean
confidence = forecast_result.conf_int()

forecast.index = test.index
confidence.index = test.index



errors = test - forecast

mae = np.mean(np.abs(errors))
rmse = np.sqrt(np.mean(errors ** 2))

nonzero = test != 0

if nonzero.any():
    mape = np.mean(
        np.abs(errors[nonzero] / test[nonzero])
    ) * 100
else:
    mape = np.nan

metrics = pd.DataFrame({
    "Metric": ["MAE", "RMSE", "MAPE", "AIC"],
    "Value": [mae, rmse, mape, fitted.aic]
})

metrics.to_csv(
    os.path.join(RESULTS_DIR, "sarima_interpretability_metrics.csv"),
    index=False
)

print("\nFORECAST PERFORMANCE")
print(metrics.to_string(index=False))

parameters = pd.DataFrame({
    "Parameter": fitted.params.index,
    "Coefficient": fitted.params.values
})

parameters.to_csv(
    os.path.join(RESULTS_DIR, "sarima_model_parameters.csv"),
    index=False
)

print("\nMODEL PARAMETERS")
print(parameters.to_string(index=False))


weekday_names = [
    "Monday", "Tuesday", "Wednesday",
    "Thursday", "Friday", "Saturday", "Sunday"
]

weekday_sales = sales.groupby(
    sales.index.dayofweek
).mean()

weekday_sales.index = [
    weekday_names[i] for i in weekday_sales.index
]

weekday_sales.to_csv(
    os.path.join(RESULTS_DIR, "sarima_weekday_analysis.csv"),
    header=["Average Sales"]
)

plt.figure(figsize=(10, 5))
weekday_sales.plot(kind="bar")

plt.title("Average Sales by Day of Week")
plt.xlabel("Day")
plt.ylabel("Average Sales")
plt.xticks(rotation=30)
plt.tight_layout()

plt.savefig(
    os.path.join(RESULTS_DIR, "sarima_weekday_pattern.png")
)
plt.close()


plt.figure(figsize=(12, 6))

plt.plot(
    train.index[-90:],
    train.iloc[-90:],
    label="Training Sales"
)

plt.plot(
    test.index,
    test,
    label="Actual Test Sales"
)

plt.plot(
    forecast.index,
    forecast,
    label="SARIMA Forecast"
)

plt.fill_between(
    forecast.index,
    confidence.iloc[:, 0].values,
    confidence.iloc[:, 1].values,
    alpha=0.2,
    label="95% Confidence Interval"
)

plt.title("SARIMA Actual vs Forecast Sales")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.legend()
plt.tight_layout()

plt.savefig(
    os.path.join(RESULTS_DIR, "sarima_interpretable_forecast.png")
)
plt.close()


plt.figure(figsize=(12, 5))

plt.plot(errors.index, errors.values)
plt.axhline(0, linestyle="--")

plt.title("SARIMA Forecast Errors")
plt.xlabel("Date")
plt.ylabel("Actual - Forecast")
plt.tight_layout()

plt.savefig(
    os.path.join(RESULTS_DIR, "sarima_forecast_errors.png")
)
plt.close()


residuals = pd.Series(
    np.asarray(fitted.resid),
    index=train.index
).dropna()

plt.figure(figsize=(12, 5))

plt.plot(residuals.index, residuals.values)
plt.axhline(0, linestyle="--")

plt.title("SARIMA Training Residuals")
plt.xlabel("Date")
plt.ylabel("Residual")
plt.tight_layout()

plt.savefig(
    os.path.join(RESULTS_DIR, "sarima_interpretable_residuals.png")
)
plt.close()

# Residual distribution

plt.figure(figsize=(8, 5))

plt.hist(residuals, bins=40, edgecolor="black")

plt.title("SARIMA Residual Distribution")
plt.xlabel("Residual")
plt.ylabel("Frequency")
plt.tight_layout()

plt.savefig(
    os.path.join(RESULTS_DIR, "sarima_residual_distribution.png")
)
plt.close()

# Residual autocorrelation

fig, ax = plt.subplots(figsize=(10, 5))

plot_acf(
    residuals,
    lags=35,
    ax=ax
)

ax.set_title("SARIMA Residual Autocorrelation")
plt.tight_layout()

plt.savefig(
    os.path.join(RESULTS_DIR, "sarima_interpretable_acf.png")
)
plt.close()


forecast_report = pd.DataFrame({
    "date": test.index,
    "actual_sales": test.values,
    "predicted_sales": forecast.values,
    "forecast_error": errors.values,
    "absolute_error": np.abs(errors.values),
    "lower_confidence": confidence.iloc[:, 0].values,
    "upper_confidence": confidence.iloc[:, 1].values
})

forecast_report.to_csv(
    os.path.join(RESULTS_DIR, "sarima_interpretability_forecast.csv"),
    index=False
)


report_path = os.path.join(
    RESULTS_DIR, "sarima_interpretability_report.txt"
)

with open(report_path, "w") as file:

    file.write("SARIMA MODEL INTERPRETABILITY REPORT\n")
    file.write("=" * 45 + "\n\n")

    file.write("Selected model:\n")
    file.write("SARIMA(1,0,1)x(1,0,1,7)\n\n")

    file.write("Training observations: " + str(len(train)) + "\n")
    file.write("Testing observations: " + str(len(test)) + "\n\n")

    file.write("Forecast performance:\n")
    file.write(metrics.to_string(index=False) + "\n\n")

    file.write("Model parameters:\n")
    file.write(parameters.to_string(index=False) + "\n\n")

    file.write("Average sales by weekday:\n")
    file.write(weekday_sales.to_string() + "\n\n")

    file.write("Residual mean: " + str(residuals.mean()) + "\n")
    file.write("Residual standard deviation: " + str(residuals.std()) + "\n")

    file.write("\nInterpretation:\n")
    file.write(
        "The model uses autoregressive and moving-average "
        "terms, together with weekly seasonal terms, to "
        "forecast sales. Model coefficients describe these "
        "relationships. Residual and forecast-error plots "
        "help identify patterns not captured by the model.\n"
    )


print("\nALL DASHBOARD FILES GENERATED!")
print("-----------------------------------------")
print("Results saved in:", RESULTS_DIR)

print("\nGenerated visualizations:")
print("- sarima_weekday_pattern.png")
print("- sarima_interpretable_forecast.png")
print("- sarima_forecast_errors.png")
print("- sarima_interpretable_residuals.png")
print("- sarima_residual_distribution.png")
print("- sarima_interpretable_acf.png")

print("\nGenerated reports:")
print("- sarima_interpretability_metrics.csv")
print("- sarima_model_parameters.csv")
print("- sarima_weekday_analysis.csv")
print("- sarima_interpretability_forecast.csv")
print("- sarima_interpretability_report.txt")
