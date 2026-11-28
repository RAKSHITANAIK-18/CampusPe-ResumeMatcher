
import pandas as pd
import numpy as np
import joblib

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Load test data
X_test = pd.read_csv("data/X_test.csv")
y_test = pd.read_csv("data/y_test.csv").values.ravel()

# Load both models
original_model = joblib.load(
    "models/gradient_boosting.pkl"
)

tuned_model = joblib.load(
    "models/tuned_gradient_boosting.pkl"
)

# Generate predictions
original_predictions = original_model.predict(X_test)
tuned_predictions = tuned_model.predict(X_test)

# Calculate metrics
def evaluate_model(name, actual, predicted):

    return {
        "Model": name,
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(
            mean_squared_error(actual, predicted)
        ),
        "R2": r2_score(actual, predicted)
    }

results = pd.DataFrame([
    evaluate_model(
        "Original Gradient Boosting",
        y_test,
        original_predictions
    ),
    evaluate_model(
        "Tuned Gradient Boosting",
        y_test,
        tuned_predictions
    )
])

print("\n========== ORIGINAL VS TUNED MODEL ==========")

print(results.round(3).to_string(index=False))

# Determine improvement
original_mae = results.iloc[0]["MAE"]
tuned_mae = results.iloc[1]["MAE"]

print("\n========== COMPARISON ==========")

print("Original MAE:", round(original_mae, 3))
print("Tuned MAE:", round(tuned_mae, 3))

if tuned_mae < original_mae:
    print("Result: Tuning improved test MAE.")
elif tuned_mae > original_mae:
    print("Result: Tuning did not improve test MAE.")
else:
    print("Result: Both models have equal test MAE.")

# Save report
results.to_csv(
    "reports/tuned_model_comparison.csv",
    index=False
)

print("\nReport saved:")
print("reports/tuned_model_comparison.csv")

print("\n========== ANALYSIS COMPLETE ==========")
