
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load datasets
original = pd.read_csv("data/cleaned_training_data.csv")
features = pd.read_csv("data/feature_engineered_data.csv")

# Recreate same train-test split
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(
        features,
        groups=original["profile_id"]
    )
)

# Prepare test data
X_test = features.iloc[test_idx].drop(
    columns=["composite"]
)

y_actual = features.iloc[test_idx]["composite"]

# Load model
model = joblib.load("models/gradient_boosting.pkl")

# Predictions
y_predicted = model.predict(X_test)

# Create category report
category_data = original.iloc[test_idx][
    ["job_function"]
].copy()

category_data["Actual"] = y_actual.values
category_data["Predicted"] = y_predicted

category_data["Absolute_Error"] = np.abs(
    category_data["Actual"] -
    category_data["Predicted"]
)

# Calculate performance for each category
report = category_data.groupby("job_function").agg(
    Records=("Actual", "count"),
    MAE=("Absolute_Error", "mean"),
    Actual_Mean=("Actual", "mean"),
    Predicted_Mean=("Predicted", "mean")
).reset_index()

report["MAE"] = report["MAE"].round(3)
report["Actual_Mean"] = report["Actual_Mean"].round(2)
report["Predicted_Mean"] = report["Predicted_Mean"].round(2)

print("\n========== PERFORMANCE BY JOB CATEGORY ==========")

print(report.to_string(index=False))

# Save report
report.to_csv(
    "reports/category_performance.csv",
    index=False
)

print("\nReport saved:")
print("reports/category_performance.csv")

print("\n========== ANALYSIS COMPLETE ==========")
