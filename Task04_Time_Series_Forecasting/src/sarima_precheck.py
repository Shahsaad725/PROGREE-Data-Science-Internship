
import pandas as pd
import os

# Load dataset
data = pd.read_csv("data/retail_sales.csv")

# Convert date column
data["date"] = pd.to_datetime(data["date"])

# Sort chronologically
data = data.sort_values("date").reset_index(drop=True)

# Check date information
print("SARIMA DATA VALIDATION")
print("-" * 40)

print("Total observations:", len(data))
print("Starting date:", data["date"].min())
print("Ending date:", data["date"].max())

# Check duplicate dates
print("\nDuplicate dates:", data["date"].duplicated().sum())

# Calculate differences between consecutive dates
date_differences = data["date"].diff().dropna()

# Identify gaps
missing_intervals = date_differences[
    date_differences > pd.Timedelta(days=1)
]

print("\nNon-daily intervals:", len(missing_intervals))

if len(missing_intervals) > 0:
    print("\nDate gaps detected:")

    for index in missing_intervals.index:
        previous_date = data.loc[index - 1, "date"]
        current_date = data.loc[index, "date"]

        print(
            previous_date.date(),
            "to",
            current_date.date(),
            "| Gap:",
            date_differences.loc[index].days,
            "days"
        )
else:
    print("All observations are consecutive daily dates.")

# Check missing sales values
print("\nMissing sales:", data["sales"].isna().sum())

# Check zero sales
print("Zero-sales observations:", (data["sales"] == 0).sum())

print("\nValidation completed!")
