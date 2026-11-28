
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

# Load datasets
features = pd.read_csv("data/feature_engineered_data.csv")
original = pd.read_csv("data/cleaned_training_data.csv")

# Input features and target
X = features.drop(columns=["composite"])
y = features["composite"]

# Group using candidate profile ID
groups = original["profile_id"]

# Split: 80% training, 20% testing
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_indices, test_indices = next(
    splitter.split(X, y, groups=groups)
)

X_train = X.iloc[train_indices]
X_test = X.iloc[test_indices]

y_train = y.iloc[train_indices]
y_test = y.iloc[test_indices]

# Save datasets
X_train.to_csv("data/X_train.csv", index=False)
X_test.to_csv("data/X_test.csv", index=False)

y_train.to_csv("data/y_train.csv", index=False)
y_test.to_csv("data/y_test.csv", index=False)

# Verify split
train_profiles = set(groups.iloc[train_indices])
test_profiles = set(groups.iloc[test_indices])

print("\n========== DATASET SPLITTING ==========")

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

print("\nTraining percentage:",
      round(len(X_train) / len(X) * 100, 2), "%")

print("Testing percentage:",
      round(len(X_test) / len(X) * 100, 2), "%")

print("\nTraining candidate profiles:", len(train_profiles))
print("Testing candidate profiles:", len(test_profiles))

print("\nOverlapping candidate profiles:",
      len(train_profiles.intersection(test_profiles)))

print("\nSaved training and testing datasets.")

print("\n========== SPLITTING COMPLETE ==========")
