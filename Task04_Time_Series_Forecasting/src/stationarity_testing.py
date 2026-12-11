
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller
import os

os.makedirs("results", exist_ok=True)

data = pd.read_csv("data/retail_sales.csv")

data["date"] = pd.to_datetime(data["date"])

data = data.sort_values("date").copy()

sales = data["sales"].dropna()


plt.figure(figsize=(12, 5))

plt.plot(data["date"], sales)

plt.title("Original Daily Retail Sales")
plt.xlabel("Date")
plt.ylabel("Sales")

plt.grid(True)
plt.savefig("results/original_sales.png")
plt.close()

print("Original sales graph saved!")


# ADF

def perform_adf_test(series, title):

    print("\n" + "=" * 45)
    print(title)
    print("=" * 45)

    result = adfuller(series, autolag="AIC", result_object=False)

    print("ADF Statistic:", result[0])
    print("p-value:", result[1])
    print("Number of Lags:", result[2])
    print("Observations Used:", result[3])

    print("\nCritical Values:")

    for key, value in result[4].items():
        print(key, ":", value)

    if result[1] <= 0.05:
        print("\nConclusion: The series is STATIONARY.")
        return True

    else:
        print("\nConclusion: The series is NON-STATIONARY.")
        return False


# Test original sales

is_stationary = perform_adf_test(
    sales,
    "ADF TEST - ORIGINAL SALES"
)


if not is_stationary:

    print("\nApplying first-order differencing...")

    differenced_sales = sales.diff().dropna()

    # Visualize differenced sales

    plt.figure(figsize=(12, 5))

    plt.plot(data["date"].iloc[1:], differenced_sales)

    plt.title("First-Order Differenced Daily Sales")
    plt.xlabel("Date")
    plt.ylabel("Differenced Sales")

    plt.grid(True)
    plt.savefig("results/differenced_sales.png")
    plt.close()

    print("Differenced sales graph saved!")

    # Test differenced sales

    perform_adf_test(
        differenced_sales,
        "ADF TEST - FIRST DIFFERENCED SALES"
    )

else:

    print("\nDifferencing is not required based on the ADF test.")


print("\nStationarity Testing Completed!")
