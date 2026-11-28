
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import GroupShuffleSplit

# ==========================================
# 1. LOAD DATASETS
# ==========================================

original = pd.read_csv("data/cleaned_training_data.csv")
features = pd.read_csv("data/feature_engineered_data.csv")

# ==========================================
# 2. RECREATE TRAIN-TEST SPLIT
# ==========================================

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

# ==========================================
# 3. PREPARE TEST DATA
# ==========================================

X_test = features.iloc[test_idx].drop(
    columns=["composite"]
)

y_actual = features.iloc[test_idx]["composite"]

# ==========================================
# 4. LOAD TRAINED MODEL
# ==========================================

model = joblib.load("models/gradient_boosting.pkl")

# ==========================================
# 5. GENERATE PREDICTIONS
# ==========================================

y_predicted = model.predict(X_test)

# ==========================================
# 6. CREATE PREDICTION REPORT
# ==========================================

results = original.iloc[test_idx][
    ["profile_id", "title", "job_function"]
].copy()

results["Actual_Score"] = y_actual.values

results["Predicted_Score"] = y_predicted

results["Absolute_Error"] = np.abs(
    results["Actual_Score"] -
    results["Predicted_Score"]
)

# ==========================================
# 7. IDENTIFY CHALLENGING PREDICTIONS
# ==========================================

results = results.sort_values(
    by="Absolute_Error",
    ascending=False
)

print("\n========== TOP 10 CHALLENGING PREDICTIONS ==========")

print(
    results.head(10).round(2).to_string(index=False)
)

# ==========================================
# 8. SAVE COMPLETE REPORT
# ==========================================

results.to_csv(
    "reports/prediction_error_analysis.csv",
    index=False
)

print("\nTotal test predictions:", len(results))

print("\nReport saved:")
print("reports/prediction_error_analysis.csv")

print("\n========== ANALYSIS COMPLETE ==========")
