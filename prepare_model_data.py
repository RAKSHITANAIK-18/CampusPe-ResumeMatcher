
import pandas as pd

# Load feature-engineered dataset
df = pd.read_csv("data/feature_engineered_data.csv")

print("\n========== MODEL DATA PREPARATION ==========")

# Target variable
target = "composite"

# Remove target from input features
X = df.drop(columns=[target])

# Target scores
y = df[target]

print("\nInput feature columns:")
print(list(X.columns))

print("\nNumber of input features:", X.shape[1])

print("\nInput dataset shape:", X.shape)

print("\nTarget dataset shape:", y.shape)

print("\nTarget score summary:")
print(y.describe())

print("\nMissing values in input features:")
print(X.isnull().sum())

print("\nTarget missing values:", y.isnull().sum())

print("\n========== MODEL DATA READY ==========")
