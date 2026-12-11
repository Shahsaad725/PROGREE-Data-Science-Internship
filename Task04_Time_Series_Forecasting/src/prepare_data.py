import pandas as pd

data = pd.read_csv("data/retail_sales.csv")

data["date"] = pd.to_datetime(data["date"])

print("\nData Types:\n",data.dtypes)

print("\nSales Statistics:")
print(data["sales"].describe())

print("\nIs Data Sorted By Date:")
print(data["date"].is_monotonic_increasing)

print("\nDuplicate Dates: ",data["date"].duplicated().sum())