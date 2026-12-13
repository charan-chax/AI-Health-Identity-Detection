
import joblib
import pandas as pd
from pathlib import Path

# Locate trained model
MODEL_PATH = Path(__file__).parent / "health_model.pkl"

# Load model
model = joblib.load(MODEL_PATH)


def predict_health(values):

    columns = [
        "Pregnancies",
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI",
        "DiabetesPedigreeFunction",
        "Age"
    ]

    # Convert input into DataFrame
    input_data = pd.DataFrame([values], columns=columns)

    # Get prediction
    prediction = model.predict(input_data)[0]

    # Get prediction probability
    probability = model.predict_proba(input_data)[0][1]

    return int(prediction), float(probability)
