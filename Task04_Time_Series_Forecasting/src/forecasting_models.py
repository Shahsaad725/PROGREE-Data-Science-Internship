import pandas as pd
import numpy as np
import os

os.makedirs("results", exist_ok=True)

data = pd.read_csv("data/retail_sales.csv")

data["date"] = pd.to_datetime(data["date"])

data = data.sort_values("date").copy()

sales = data["sales"]

#training size
train_size = int(len(data)*0.80)

#splitting dataset into test and train datasets
train = data.iloc[:train_size].copy()
test = data.iloc[train_size:].copy()

print("Total observations:", len(data))

print("Training observations:", len(train))
print("Testing observations:", len(test))

print("\nTraining period:")
print(train["date"].min(), "to", train["date"].max())

print("\nTesting period:")
print(test["date"].min(), "to", test["date"].max())

print("\nTrain-test splitting completed!")