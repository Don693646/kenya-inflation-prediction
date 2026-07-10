import os
import joblib
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

model_path = os.path.join(BASE_DIR, "models", "inflation_model.pkl")
model = joblib.load(model_path)

year = int(input("Enter a year (e.g. 2030): "))

prediction = model.predict(np.array([[year]]))

print(f"Predicted Kenya inflation for {year}: {prediction[0]:.2f}%")