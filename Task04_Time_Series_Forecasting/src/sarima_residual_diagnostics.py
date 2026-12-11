
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.graphics.tsaplots import plot_acf
from scipy.stats import jarque_bera

warnings.filterwarnings("ignore")

os.makedirs("results", exist_ok=True)

# Load prepared data
data = pd.read_csv("results/sarima_daily_data.csv")

data["date"] = pd.to_datetime(data["date"])
data = data.sort_values("date").set_index("date")

sales = data["sales"].astype(float).asfreq("D")

# Reproduce chronological training split
split = int(len(sales) * 0.80)
train = sales.iloc[:split]

# Best SARIMA configuration
model = SARIMAX(
    train,
    order=(1, 0, 1),
    seasonal_order=(1, 0, 1, 7),
    enforce_stationarity=False,
    enforce_invertibility=False
)

fitted = model.fit(disp=False, maxiter=100)

# Extract training residuals
residuals = fitted.resid.dropna()

print("SARIMA RESIDUAL DIAGNOSTICS")
print("-" * 45)

print("Residual observations:", len(residuals))
print("Mean:", residuals.mean())
print("Standard deviation:", residuals.std())

# 1. Residual time-series plot
plt.figure(figsize=(13, 5))
plt.plot(residuals)
plt.axhline(0, linestyle="--")
plt.title("SARIMA Residual Time Series")
plt.xlabel("Date")
plt.ylabel("Residuals")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("results/sarima_residual_series.png", dpi=200)
plt.close()

# 2. Residual histogram
plt.figure(figsize=(9, 5))
plt.hist(residuals, bins=40, edgecolor="black")
plt.title("SARIMA Residual Distribution")
plt.xlabel("Residuals")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("results/sarima_residual_histogram.png", dpi=200)
plt.close()

# 3. Residual ACF
plt.figure(figsize=(11, 5))
plot_acf(residuals, lags=35)
plt.title("SARIMA Residual ACF")
plt.tight_layout()
plt.savefig("results/sarima_residual_acf.png", dpi=200)
plt.close()

# 4. Ljung-Box test
lb = acorr_ljungbox(
    residuals,
    lags=[7, 14, 21, 28],
    return_df=True
)

lb.to_csv("results/sarima_ljung_box.csv")

print("\nLJUNG-BOX TEST")
print(lb)

# 5. Jarque-Bera test
jb = jarque_bera(residuals)

print("\nJARQUE-BERA TEST")
print("Statistic:", jb.statistic)
print("P-value:", jb.pvalue)

# Save summary
summary = pd.DataFrame({
    "metric": [
        "Mean",
        "Standard Deviation",
        "Minimum",
        "Maximum",
        "Jarque-Bera Statistic",
        "Jarque-Bera P-value"
    ],
    "value": [
        residuals.mean(),
        residuals.std(),
        residuals.min(),
        residuals.max(),
        jb.statistic,
        jb.pvalue
    ]
})

summary.to_csv(
    "results/sarima_residual_summary.csv",
    index=False
)

print("\nAll diagnostic files saved successfully!")
