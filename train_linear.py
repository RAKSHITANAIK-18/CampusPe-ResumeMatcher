
import pandas as pd
import joblib

from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Load datasets
X_train = pd.read_csv("data/X_train.csv")
X_test = pd.read_csv("data/X_test.csv")

y_train = pd.read_csv("data/y_train.csv").squeeze()
y_test = pd.read_csv("data/y_test.csv").squeeze()

print("\n========== LINEAR REGRESSION TRAINING ==========")

# Create pipeline
model = Pipeline([
    ("scaler", StandardScaler()),
    ("regressor", LinearRegression())
])

# Train
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

# Evaluation
mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
rmse = mse ** 0.5
r2 = r2_score(y_test, predictions)

print("\nModel: Linear Regression")
print("MAE:", round(mae, 3))
print("RMSE:", round(rmse, 3))
print("R2 Score:", round(r2, 3))

# Save model
joblib.dump(model, "models/linear_regression.pkl")

# Append results
results = pd.read_csv("reports/model_comparison.csv")

new_result = pd.DataFrame([{
    "model": "Linear Regression",
    "MAE": mae,
    "RMSE": rmse,
    "R2": r2
}])

results = pd.concat(
    [results, new_result],
    ignore_index=True
)

results.to_csv("reports/model_comparison.csv", index=False)

print("\nModel saved successfully.")
print("Comparison results updated.")

print("\n========== TRAINING COMPLETE ==========")
