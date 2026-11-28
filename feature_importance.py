
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# Load trained model
model = joblib.load("models/gradient_boosting.pkl")

# Load feature names
X_train = pd.read_csv("data/X_train.csv")

# Extract feature importance
importance = model.feature_importances_

importance_df = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": importance
})

# Sort by importance
importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\n========== FEATURE IMPORTANCE ==========")

print(importance_df.to_string(index=False))

# Save report
importance_df.to_csv(
    "reports/feature_importance.csv",
    index=False
)

# Create chart
plt.figure(figsize=(10, 6))

plt.barh(
    importance_df["Feature"],
    importance_df["Importance"]
)

plt.xlabel("Importance")
plt.ylabel("Features")
plt.title("Gradient Boosting Feature Importance")

plt.gca().invert_yaxis()

plt.tight_layout()

plt.savefig(
    "reports/feature_importance.png"
)

plt.show()

print("\nChart saved to reports/feature_importance.png")
print("Report saved to reports/feature_importance.csv")

print("\n========== ANALYSIS COMPLETE ==========")
