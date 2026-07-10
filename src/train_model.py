import pandas as pd
import numpy as np
import os

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# Locate the data folder
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")

# Load dataset
csv_file = [f for f in os.listdir(DATA_DIR) if f.endswith(".csv")][0]
df = pd.read_csv(os.path.join(DATA_DIR, csv_file), skiprows=4)

# Select Kenya
kenya = df[df["Country Name"] == "Kenya"]

years = []
inflation = []

for year in range(1960, 2026):
    value = kenya[str(year)].values[0]
    if not pd.isna(value):
        years.append(year)
        inflation.append(value)

X = np.array(years).reshape(-1, 1)
y = np.array(inflation)

# Split data into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(random_state=42),
    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )
}

best_model = None
best_score = float("-inf")

for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    print(f"\n{name}")
    print(f"MAE: {mae:.2f}")
    print(f"R2: {r2:.4f}")

    if r2 > best_score:
        best_score = r2
        best_model = model

model = best_model
print("\nBest model selected successfully!")
import matplotlib.pyplot as plt

# Predict future inflation (2026–2035)
future_years = np.arange(2026, 2036).reshape(-1, 1)
future_predictions = model.predict(future_years)

# Plot historical data
plt.figure(figsize=(10,5))
plt.plot(years, inflation, label="Historical Inflation")

# Plot future predictions
plt.plot(future_years.flatten(),
         future_predictions,
         color="orange",
         linewidth=2,
         label="Predicted Inflation")

plt.title("Kenya Inflation Prediction")
plt.xlabel("Year")
plt.ylabel("Inflation (%)")
plt.legend()
plt.grid(True)
plt.show()
import joblib

model_path = os.path.join(BASE_DIR, "models", "inflation_model.pkl")
joblib.dump(model, model_path)

print("Model saved successfully!")
print(model_path)