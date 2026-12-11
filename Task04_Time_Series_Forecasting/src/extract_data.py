
import csv
import os

input_file = "train.csv"

os.makedirs("data", exist_ok=True)

output_file = "data/retail_sales.csv"

# Selection criteria for each row
selected_store = "1"
selected_family = "GROCERY I"

count = 0

with open(input_file, "r", newline="", encoding="utf-8") as source:

    reader = csv.DictReader(source)

    with open(output_file, "w", newline="", encoding="utf-8") as target:

        fields = ["date", "sales", "onpromotion"]

        writer = csv.DictWriter(
            target,
            fieldnames=fields
        )

        writer.writeheader()

        for row in reader:

            if (
                row["store_nbr"] == selected_store
                and row["family"] == selected_family
            ):

                writer.writerow({
                    "date": row["date"],
                    "sales": row["sales"],
                    "onpromotion": row["onpromotion"]
                })

                count += 1

print("Data extraction completed!")
print("Selected observations:", count)
print("Output file:", output_file)
