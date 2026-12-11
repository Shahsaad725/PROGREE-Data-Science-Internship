
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose
import os

os.makedirs("results", exist_ok=True)

# Load dataset
data = pd.read_csv("data/retail_sales.csv")

data["date"] = pd.to_datetime(data["date"])
data = data.sort_values("date").copy()
data = data[["date", "sales"]].dropna().copy()

data = data.set_index("date"())

sales = data["sales"]

# Additive decomposition with weekly seasonality
decomposition = seasonal_decompose(
    sales,
    model="additive",
    period=7,
    extrapolate_trend="freq"
)

# Extract components
trend = decomposition.trend
seasonal = decomposition.seasonal
residual = decomposition.resid

# Save decomposition plot
fig = decomposition.plot()
fig.set_size_inches(14, 10)
fig.suptitle(
    "Time Series Decomposition - Daily Retail Sales",
    fontsize=14,
    y=1.02
)

plt.tight_layout()
plt.savefig(
    "results/time_series_decomposition.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

# Save components to CSV
components = pd.DataFrame({
    "sales": sales,
    "trend": trend,
    "seasonal": seasonal,
    "residual": residual
})

components.to_csv(
    "results/decomposition_components.csv"
)

# Print numerical summary
print("\nTIME SERIES DECOMPOSITION COMPLETED")
print("=" * 50)

print("Total observations:", len(sales))
print("Seasonal period:", 7)
print("Decomposition model: Additive")

print("\nCOMPONENT SUMMARY")
print("=" * 50)

for name, component in [
    ("Trend", trend),
    ("Seasonal", seasonal),
    ("Residual", residual)
]:
    print(f"\n{name}:")
    print("Mean:", component.mean())
    print("Standard Deviation:", component.std())
    print("Minimum:", component.min())
    print("Maximum:", component.max())

print("\nWEEKLY SEASONAL PATTERN")
print("=" * 50)

weekly_pattern = seasonal.iloc[:7]

for i, value in enumerate(weekly_pattern):
    print(f"Day position {i + 1}: {value:.2f}")

print("\nRESIDUAL CHECK")
print("=" * 50)
print("Missing residual values:", residual.isna().sum())

print("\nFILES SAVED:")
print("results/time_series_decomposition.png")
print("results/decomposition_components.csv")

print("\nDecomposition analysis finished successfully!")
