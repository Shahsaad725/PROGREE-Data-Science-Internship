
import pandas as pd
import os

# Load original dataset
data = pd.read_csv("data/retail_sales.csv")

# Convert date column
data["date"] = pd.to_datetime(data["date"])

# Sort chronologically
data = data.sort_values("date")

# Set date as index
data = data.set_index("date")

# Generate complete daily date range
full_dates = pd.date_range(
    start=data.index.min(),
    end=data.index.max(),
    freq="D"
)

# Reindex to include missing dates
daily_data = data.reindex(full_dates)

# Identify newly inserted dates
missing_dates = daily_data["sales"].isna()

print("Missing dates identified:", missing_dates.sum())

print("\nDates to be filled:")
print(daily_data.index[missing_dates])

# Assumption: missing dates represent days with no recorded sales
# due to store closure or no transactions.
daily_data.loc[missing_dates, "sales"] = 0

# Fill promotion count for dates without observations
if "onpromotion" in daily_data.columns:
    daily_data.loc[missing_dates, "onpromotion"] = 0

# Restore date column
daily_data.index.name = "date"
daily_data = daily_data.reset_index()

# Save prepared dataset
os.makedirs("results", exist_ok=True)

output_path = "results/sarima_daily_data.csv"

daily_data.to_csv(output_path, index=False)

# Final validation
print("\nSARIMA DATA PREPARATION")
print("-" * 40)

print("Original observations:", len(data))
print("Prepared observations:", len(daily_data))
print("Missing sales:", daily_data["sales"].isna().sum())
print("Zero-sales observations:", (daily_data["sales"] == 0).sum())

print("\nDate continuity:")
print(
    daily_data["date"].diff()
    .dropna()
    .value_counts()
)

print("\nSaved successfully:", output_path)
