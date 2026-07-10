import pandas as pd
import os

# Path to the data folder
data_path = os.path.join("data", "API_*.csv")

# List CSV files in the data folder
csv_files = [f for f in os.listdir("data") if f.endswith(".csv")]

print("CSV files found:", csv_files)

# Load the first CSV file
df = pd.read_csv(os.path.join("data", csv_files[0]))

print(df.head())