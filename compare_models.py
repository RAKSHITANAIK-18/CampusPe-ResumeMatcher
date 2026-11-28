
import pandas as pd

results = pd.read_csv("reports/model_comparison.csv")

print("\n========== COMPLETE MODEL COMPARISON ==========")

print(results.round(3).to_string(index=False))

best_mae = results.loc[results["MAE"].idxmin()]
best_rmse = results.loc[results["RMSE"].idxmin()]
best_r2 = results.loc[results["R2"].idxmax()]

print("\n========== BEST MODELS ==========")

print("\nBest MAE:")
print(best_mae["model"], "-", round(best_mae["MAE"], 3))

print("\nBest RMSE:")
print(best_rmse["model"], "-", round(best_rmse["RMSE"], 3))

print("\nBest R2:")
print(best_r2["model"], "-", round(best_r2["R2"], 3))

# Save sorted comparison
sorted_results = results.sort_values(
    by="MAE",
    ascending=True
)

sorted_results.to_csv(
    "reports/final_model_comparison.csv",
    index=False
)

print("\nComparison report saved:")
print("reports/final_model_comparison.csv")

print("\n========== COMPARISON COMPLETE ==========")
