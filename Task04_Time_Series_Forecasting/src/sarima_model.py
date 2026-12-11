
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")

# Create results directory
os.makedirs("results", exist_ok=True)

# Load prepared dataset
data = pd.read_csv("results/sarima_daily_data.csv")

data["date"] = pd.to_datetime(data["date"])
data = data.sort_values("date").set_index("date")

sales = data["sales"].astype(float).asfreq("D")

# Chronological 80/20 split
split = int(len(sales) * 0.80)

train = sales.iloc[:split]
test = sales.iloc[split:]

print("SARIMA MODEL DEVELOPMENT")
print("-" * 45)
print("Training observations:", len(train))
print("Testing observations:", len(test))
print("Seasonal period: 7")

# Candidate SARIMA configurations
models = [
    ((1, 0, 1), (1, 0, 1, 7)),
    ((1, 0, 0), (1, 0, 0, 7)),
    ((0, 0, 1), (0, 0, 1, 7)),
    ((2, 0, 1), (1, 0, 0, 7))
]

results = []
forecasts = {}

# Fit and evaluate candidates
for order, seasonal_order in models:

    model_name = (
        f"SARIMA{order}x{seasonal_order}"
    )

    print("\nTesting:", model_name)

    try:
        model = SARIMAX(
            train,
            order=order,
            seasonal_order=seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False
        )

        fitted = model.fit(
            disp=False,
            maxiter=100
        )

        prediction = fitted.get_forecast(
            steps=len(test)
        ).predicted_mean

        actual = test.values
        predicted = prediction.values

        # Evaluation metrics
        errors = actual - predicted

        mae = np.mean(np.abs(errors))
        rmse = np.sqrt(np.mean(errors ** 2))

        # Exclude zero actual values from MAPE
        nonzero = actual != 0

        mape = np.mean(
            np.abs(
                errors[nonzero] / actual[nonzero]
            )
        ) * 100

        results.append({
            "model": model_name,
            "AIC": fitted.aic,
            "BIC": fitted.bic,
            "MAE": mae,
            "RMSE": rmse,
            "MAPE": mape
        })

        forecasts[model_name] = prediction

        print("AIC:", fitted.aic)
        print("MAE:", mae)
        print("RMSE:", rmse)
        print("MAPE:", mape)

    except Exception as error:
        print("Model failed:", error)

# Check successful models
if not results:
    print("\nNo candidate model fitted successfully.")
else:

    # Compare models
    comparison = pd.DataFrame(results)

    comparison = comparison.sort_values(
        "RMSE"
    ).reset_index(drop=True)

    comparison.to_csv(
        "results/sarima_model_comparison.csv",
        index=False
    )

    print("\nMODEL COMPARISON")
    print("-" * 45)
    print(comparison.to_string(index=False))

    # Select best model by test RMSE
    best_model = comparison.iloc[0]["model"]
    best_forecast = forecasts[best_model]

    print("\nBEST MODEL:", best_model)

    # Save best predictions
    forecast_data = pd.DataFrame({
        "date": test.index,
        "actual_sales": test.values,
        "predicted_sales": best_forecast.values
    })

    forecast_data.to_csv(
        "results/sarima_best_forecast.csv",
        index=False
    )

    # Plot actual versus predicted sales
    plt.figure(figsize=(14, 6))

    plt.plot(
        test.index,
        test.values,
        label="Actual Sales"
    )

    plt.plot(
        test.index,
        best_forecast.values,
        label="SARIMA Forecast"
    )

    plt.title("SARIMA: Actual vs Predicted Sales")
    plt.xlabel("Date")
    plt.ylabel("Sales")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        "results/sarima_forecast.png",
        dpi=300
    )

    plt.close()

    print("\nFiles saved successfully:")
    print("results/sarima_model_comparison.csv")
    print("results/sarima_best_forecast.csv")
    print("results/sarima_forecast.png")
