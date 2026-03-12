import pandas as pd
import json

OUTPUT = "data/processed/train.jsonl"

data = []

# Example: cardekho dataset
df = pd.read_csv("data/raw/car data.csv")

for _, row in df.iterrows():

    question = f"What are the specifications of {row['Car_Name']}?"
    
    context = f"""
    Year: {row['Year']}
    Fuel Type: {row['Fuel_Type']}
    Transmission: {row['Transmission']}
    Selling Price: {row['Selling_Price']}
    """

    answer = f"{row['Car_Name']} ({row['Year']}) uses {row['Fuel_Type']} fuel with {row['Transmission']} transmission."

    data.append({
        "instruction": question,
        "input": context,
        "output": answer
    })

with open(OUTPUT, "w") as f:
    for item in data:
        f.write(json.dumps(item) + "\n")

print("Processed dataset saved.")