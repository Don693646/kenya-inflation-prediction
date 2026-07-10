import pandas as pd
import os

# Get the project root folder
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")

# Find all CSV files
csv_files = [f for f in os.listdir(DATA_DIR) if f.endswith(".csv")]

print("CSV files found:", csv_files)

# Load the first CSV
df = df = pd.read_csv(os.path.join(DATA_DIR, csv_files[0]), skiprows=4)

# Clean column names
df.columns = [col.strip() for col in df.columns]

# Remove completely empty rows
df.dropna(how="all", inplace=True)

print(df.info())
print(df.head())