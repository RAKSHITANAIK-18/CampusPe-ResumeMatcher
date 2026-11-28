
import pandas as pd
import numpy as np
import joblib

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Load training and testing data
X_train = pd.read_csv("data/X_train.csv")
X_test = pd.read_csv("data/X_test.csv")

y_train = pd.read_csv("data/y_train.csv").values.ravel()
y_test = pd.read_csv("data/y_test.csv").values.ravel()

# Load Gradient Boosting model
model = joblib.load("models/gradient_boosting.pkl")

# Generate predictions
train_predictions = model.predict(X_train)
test_predictions = model.predict(X_test)

# Calculate metrics
results = []

for name, actual, predicted in [
    ("Training", y_train, train_predictions),
    ("Testing", y_test, test_predictions)
]:
    results.append({
        "Dataset": name,
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "R2": r2_score(actual, predicted)
    })

report = pd.DataFrame(results)

print("\n========== OVERFITTING ANALYSIS ==========")

print(report.round(3).to_string(index=False))

# Compare training and testing performance
train_mae = report.loc[0, "MAE"]
test_mae = report.loc[1, "MAE"]

print("\n========== MODEL GENERALIZATION ==========")

print("Training MAE:", round(train_mae, 3))
print("Testing MAE:", round(test_mae, 3))
print("MAE Difference:", round(test_mae - train_mae, 3))

if test_mae > train_mae * 1.5:
    print("Observation: Possible overfitting.")
else:
    print("Observation: No strong overfitting indication based on MAE.")

# Save report
report.to_csv(
    "reports/overfitting_analysis.csv",
    index=False
)

print("\nReport saved:")
print("reports/overfitting_analysis.csv")

print("\n========== ANALYSIS COMPLETE ==========")
