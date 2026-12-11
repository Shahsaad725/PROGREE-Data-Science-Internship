import pandas as pd
import matplotlib.pyplot as plt

data = pd.read_csv("data/retail_sales.csv")

data["date"] = pd.to_datetime(data["date"])

plt.figure(figsize=(12,5))

plt.plot(data["date"], data["sales"])

plt.title("Daily Retail Sales - Store 1 (GROCERY I)")
plt.xlabel("Date")
plt.ylabel("Sales")

plt.grid(True)
plt.show()