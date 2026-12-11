
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller
import os


os.makedirs("results", exist_ok=True)

data = pd.read_csv("data/retail_sales.csv")

data["date"] = pd.to_datetime(data["date"])

data = data.sort_values("date").copy()

data = data[["date", "sales"]].dropna().copy()

sales = data["sales"]

SEASONAL_PERIOD = 7

print("Dataset loaded successfully!")
print("Total observations:", len(sales))
print("Seasonal period:", SEASONAL_PERIOD)


seasonal_diff = sales.diff(
    SEASONAL_PERIOD
).dropna()

seasonal_dates = data["date"].iloc[
    SEASONAL_PERIOD:
]

print("\nSeasonal differencing completed!")


plt.figure(figsize=(12, 5))

plt.plot(
    seasonal_dates,
    seasonal_diff
)

plt.title("Weekly Seasonal Differenced Daily Sales")

plt.xlabel("Date")
plt.ylabel("Seasonally Differenced Sales")

plt.grid(True)

plt.savefig(
    "results/seasonal_differenced_sales.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Seasonal difference graph saved!")

print("\n" + "=" * 50)
print("ADF TEST - WEEKLY SEASONAL DIFFERENCED SALES")
print("=" * 50)

result = adfuller(
    seasonal_diff,
    autolag="AIC"
)

adf_statistic = result[0]
p_value = result[1]
used_lags = result[2]
observations = result[3]
critical_values = result[4]

print("ADF Statistic:", adf_statistic)
print("P-value:", p_value)
print("Number of Lags:", used_lags)
print("Observations Used:", observations)

print("\nCritical Values:")

for key, value in critical_values.items():
    print(key, ":", value)

if p_value <= 0.05:

    print("\nConclusion: Seasonally differenced series is STATIONARY.")

else:

    print("\nConclusion: Seasonally differenced series is NON-STATIONARY.")


results = pd.DataFrame([{
    "Seasonal Period": SEASONAL_PERIOD,
    "ADF Statistic": adf_statistic,
    "P-value": p_value,
    "Number of Lags": used_lags,
    "Observations Used": observations,
    "Stationary at 5%": p_value <= 0.05
}])

results.to_csv(
    "results/seasonal_stationarity_results.csv",
    index=False
)

print("\nResults saved successfully!")

print("results/seasonal_differenced_sales.png")
print("results/seasonal_stationarity_results.csv")

print("\nSeasonal Stationarity Testing Completed!")
