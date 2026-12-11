import pandas as pd
import matplotlib.pyplot as plt

data = pd.read_csv("data/retail_sales.csv")

data["date"] = pd.to_datetime(data["date"])

data["day"] = data["date"].dt.day_name()

# Calculate average sales for each weekday
weekly_sales = data.groupby("day")["sales"].mean()

# Arrange days in correct order
days = [
    "Monday", "Tuesday", "Wednesday",
    "Thursday", "Friday", "Saturday", "Sunday"
]

weekly_sales = weekly_sales.reindex(days)

print("Average Sales by Weekday:")
print(weekly_sales)

plt.figure(figsize=(10, 5))
plt.bar(weekly_sales.index, weekly_sales.values)

plt.title("Average Retail Sales by Day of Week")
plt.xlabel("Day")
plt.ylabel("Average Sales")
plt.xticks(rotation=30)
plt.grid(axis="y")

plt.show()
