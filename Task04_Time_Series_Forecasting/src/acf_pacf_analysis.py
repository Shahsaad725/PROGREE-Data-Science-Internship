import pandas as pd
import matplotlib.pyplot as plt
import os

from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

os.makedirs("results", exist_ok=True)

data = pd.read_csv("data/retail_sales.csv")

data["date"] = pd.to_datetime(data["date"])

data = data.sort_values("date").copy()

train_size = int(len(data) * 0.80)

train = data.iloc[:train_size].copy()

# Plot ACF
plot_acf(
    train["sales"],
    lags=35
)

plt.title("Autocorrelation Function (ACF)")

# Save ACF plot
plt.savefig("results/acf_plot.png", dpi=300, bbox_inches="tight")

plt.close()

# Plot PACF
plot_pacf(
    train["sales"],
    lags=35,
    method="ywm"
)

plt.title("Partial Autocorrelation Function (PACF)")

# Save PACF plot
plt.savefig("results/pacf_plot.png", dpi=300, bbox_inches="tight")

plt.close()

print("ACF and PACF analysis completed!")

print("\nFiles saved successfully:")
print("results/acf_plot.png")
print("results/pacf_plot.png")