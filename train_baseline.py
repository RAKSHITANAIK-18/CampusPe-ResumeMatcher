
import pandas as pd
import joblib

from sklearn.dummy import DummyRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Load training and testing datasets
X_train = pd.read_csv("data/X_train.csv")
X_test = pd.read_csv("data/X_test.csv")

y_train = pd.read_csv("data/y_train.csv").squeeze()
y_test = pd.read_csv("data/y_test.csv").squeeze()

print("\n========== BASELINE MODEL TRAINING ==========")

# Create baseline model
model = DummyRegressor(strategy="mean")

# Train model
model.fit(X_train, y_train)

# Predictions
predictions = model.predict(X_test)

# Evaluation
mae = mean_absolute_error(y_test, predictions)

mse = mean_squared_error(y_test, predictions)

rmse = mse ** 0.5

r2 = r2_score(y_test, predictions)

print("\nBaseline Model: DummyRegressor")

print("\nMean Absolute Error (MAE):", round(mae, 3))
print("Root Mean Squared Error (RMSE):", round(rmse, 3))
print("R2 Score:", round(r2, 3))

print("\nAverage predicted score:",
      round(predictions.mean(), 2))

# Save model
joblib.dump(model, "models/baseline_model.pkl")

# Save results
results = pd.DataFrame([{
    "model": "DummyRegressor",
    "MAE": mae,
    "RMSE": rmse,
    "R2": r2
}])

results.to_csv(
    "reports/model_comparison.csv",
    index=False
)

print("\nModel saved to models/baseline_model.pkl")
print("Results saved to reports/model_comparison.csv")

print("\n========== BASELINE TRAINING COMPLETE ==========")
