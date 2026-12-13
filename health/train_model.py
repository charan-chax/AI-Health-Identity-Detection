
from pathlib import Path

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

# Project paths
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "dataset" / "health_data.csv"
MODEL_PATH = BASE_DIR / "health" / "health_model.pkl"

# Load dataset
data = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully!")

# Separate features and target
X = data.drop("Outcome", axis=1)
y = data["Outcome"]

# In this dataset, zero values in these columns can
# represent missing measurements.
zero_missing = [
    "Glucose", "BloodPressure",
    "SkinThickness", "Insulin", "BMI"
]

X[zero_missing] = X[zero_missing].replace(0, float("nan"))

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Build ML pipeline
model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    ))
])

# Train model
print("\nTraining Random Forest Model...")

model.fit(X_train, y_train)

# Predictions
predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]

# Evaluate model
accuracy = accuracy_score(y_test, predictions)

print("\nMODEL TRAINING COMPLETED!")
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, predictions))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

print("ROC AUC:", round(roc_auc_score(y_test, probabilities), 3))

# Save model
joblib.dump(model, MODEL_PATH)

print("\nModel saved successfully!")
print("Location:", MODEL_PATH)
