import csv

file_path = "data/retail_sales.csv"

with open(file_path, "r", newline="", encoding="utf-8") as file:
	
	reader = csv.DictReader(file)
	
	rows = list(reader)

print("\nColumn Names: ",reader.fieldnames)
print("\nTotal Observations: ",len(rows))

print("\nRecords: ")
for row in rows[:5]:
	print("\n",row)
	
print("\nFirst Date:")
print(rows[0]["date"])

print("\nLast Date:")
print(rows[-1]["date"])

print("\nMissing Values:")

for column in reader.fieldnames:
	missing = sum(
	    1 for row in rows if row[column]==""
	    	)
	print(column, ":", missing)
	