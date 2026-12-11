
import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
data = pd.read_csv("data/retail_sales.csv")

# Convert date column
data["date"] = pd.to_datetime(data["date"])

# Extract month number
data["month"] = data["date"].dt.month

# Calculate average sales for each month
monthly_sales = data.groupby("month")["sales"].mean()

# Month names
months = [
    "January", "February", "March",
    "April", "May", "June",
    "July", "August", "September",
    "October", "November", "December"
]

# Replace month numbers with names
monthly_sales.index = [
    months[month - 1] for month in monthly_sales.index
]

# Display results
print("Average Sales by Month:")
print(monthly_sales)

# Visualize monthly sales
plt.figure(figsize=(11, 5))

plt.bar(monthly_sales.index, monthly_sales.values)

plt.title("Average Retail Sales by Month")
plt.xlabel("Month")
plt.ylabel("Average Sales")

plt.xticks(rotation=30)
plt.grid(axis="y")

plt.show()
