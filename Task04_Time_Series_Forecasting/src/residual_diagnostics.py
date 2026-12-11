
import pandas as pd
import matplotlib.pyplot as plt
import os

from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.graphics.gofplots import qqplot
from statsmodels.stats.diagnostic import acorr_ljungbox
from scipy.stats import jarque_bera

os.makedirs("results", exist_ok=True)

# Load decomposition components
data = pd.read_csv("results/decomposition_components.csv")

residuals = data["residual"].dropna()

print("Residual data loaded successfully!")
print("Total residual observations:", len(residuals))


# 1. Residual time-series plot
plt.figure(figsize=(12, 5))

plt.plot(residuals)

plt.axhline(y=0, linestyle="--")

plt.title("Residual Time Series")
plt.xlabel("Observation")
plt.ylabel("Residuals")
plt.grid(True)

plt.savefig(
    "results/residual_time_series.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# 2. Residual histogram
plt.figure(figsize=(10, 5))

plt.hist(residuals, bins=40, edgecolor="black")

plt.title("Distribution of Residuals")
plt.xlabel("Residual Value")
plt.ylabel("Frequency")
plt.grid(True)

plt.savefig(
    "results/residual_histogram.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# 3. Residual Q-Q plot
plt.figure(figsize=(7, 7))

qqplot(residuals, line="s", ax=plt.gca())

plt.title("Residual Q-Q Plot")
plt.grid(True)

plt.savefig(
    "results/residual_qq_plot.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# 4. Residual ACF plot
plt.figure(figsize=(10, 5))

plot_acf(residuals, lags=35)

plt.title("Residual Autocorrelation (ACF)")

plt.savefig(
    "results/residual_acf.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# 5. Ljung-Box test
print("\n" + "=" * 50)
print("LJUNG-BOX TEST")
print("=" * 50)

ljung_box = acorr_ljungbox(
    residuals,
    lags=[7, 14, 21, 28],
    return_df=True
)

print(ljung_box)


# 6. Jarque-Bera normality test
print("\n" + "=" * 50)
print("JARQUE-BERA NORMALITY TEST")
print("=" * 50)

jb_statistic, jb_pvalue = jarque_bera(residuals)

print("JB Statistic:", jb_statistic)
print("P-value:", jb_pvalue)

if jb_pvalue <= 0.05:
    print("Conclusion: Residuals are NOT normally distributed.")
else:
    print("Conclusion: No significant evidence against normality.")


# 7. Descriptive statistics
print("\n" + "=" * 50)
print("RESIDUAL DESCRIPTIVE STATISTICS")
print("=" * 50)

print(residuals.describe())


# 8. Save statistical results
ljung_box.to_csv(
    "results/ljung_box_results.csv"
)

summary = pd.DataFrame([{
    "JB Statistic": jb_statistic,
    "JB P-value": jb_pvalue,
    "Residual Mean": residuals.mean(),
    "Residual Std": residuals.std(),
    "Residual Minimum": residuals.min(),
    "Residual Maximum": residuals.max()
}])

summary.to_csv(
    "results/residual_diagnostics_summary.csv",
    index=False
)


print("\n" + "=" * 50)
print("RESIDUAL DIAGNOSTICS COMPLETED")
print("=" * 50)

print("\nFiles saved:")
print("results/residual_time_series.png")
print("results/residual_histogram.png")
print("results/residual_qq_plot.png")
print("results/residual_acf.png")
print("results/ljung_box_results.csv")
print("results/residual_diagnostics_summary.csv")
