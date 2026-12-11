import pandas as pd

data = pd.read_csv("data/retail_sales.csv")

data["date"] = pd.to_datetime(data["date"])

data = data.sort_values("date").copy()

# Extract date-based features
data["day"] = data["date"].dt.day
data["month"] = data["date"].dt.month
data["year"] = data["date"].dt.year
data["day_of_week"] = data["date"].dt.dayofweek

# Identify weekends
data["is_weekend"] = (data["day_of_week"] >= 5).astype(int)

# The Lag Fearture: used for historical patterns
data["sales_lag_1"] = data["sales"].shift(1)

data["sales_lag_7"] = data["sales"].shift(7)

data["rolling_mean_7"] = (
data["sales"].shift(1).rolling(window = 7).mean()
)

features = data.dropna().copy()

print("\nFirst five Rowa:")
print(features.head())

print("\nDataset Shape:")
print(features.shape)

print("\nFeature Column: ")
print(features.columns.tolist())

print("\nMissing Values: ")
print(features.isnull().sum())