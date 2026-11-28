
import pandas as pd
import joblib

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import GroupKFold, GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load training data
X_train = pd.read_csv("data/X_train.csv")
y_train = pd.read_csv("data/y_train.csv").values.ravel()

# Load original dataset for profile groups
original = pd.read_csv("data/cleaned_training_data.csv")

# Recreate the same train-test split
from sklearn.model_selection import GroupShuffleSplit

features = pd.read_csv("data/feature_engineered_data.csv")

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

train_groups = original.iloc[train_idx]["profile_id"].values

# Define grouped cross-validation
group_cv = GroupKFold(n_splits=3)

# Define model
model = GradientBoostingRegressor(
    random_state=42
)

# Hyperparameter options
param_grid = {
    "n_estimators": [100, 150, 200],
    "learning_rate": [0.03, 0.05, 0.1],
    "max_depth": [2, 3, 4],
    "min_samples_split": [5, 10],
    "min_samples_leaf": [2, 4]
}

# Grid search
search = GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    scoring="neg_mean_absolute_error",
    cv=group_cv,
    n_jobs=-1,
    verbose=1
)

print("\n========== HYPERPARAMETER TUNING ==========")

search.fit(
    X_train,
    y_train,
    groups=train_groups
)

# Best parameters
print("\nBest Parameters:")
print(search.best_params_)

print("\nBest Cross-Validation MAE:")
print(round(-search.best_score_, 3))

# Save tuned model
joblib.dump(
    search.best_estimator_,
    "models/tuned_gradient_boosting.pkl"
)

# Save tuning results
tuning_results = pd.DataFrame(search.cv_results_)

tuning_results.to_csv(
    "reports/hyperparameter_tuning_results.csv",
    index=False
)

print("\nTuned model saved:")
print("models/tuned_gradient_boosting.pkl")

print("\nTuning report saved:")
print("reports/hyperparameter_tuning_results.csv")

print("\n========== TUNING COMPLETE ==========")
