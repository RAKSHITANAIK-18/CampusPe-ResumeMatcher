
import pandas as pd

# Load prediction error report
results = pd.read_csv(
    "reports/prediction_error_analysis.csv"
)

# Select five largest prediction errors
challenging_cases = results.head(5).copy()

print("\n========== FIVE CHALLENGING CASES ==========")

for index, row in challenging_cases.iterrows():

    print("\nCase:", index + 1)
    print("Job Title:", row["title"])
    print("Actual Score:", row["Actual_Score"])
    print("Predicted Score:", round(row["Predicted_Score"], 2))
    print("Absolute Error:", round(row["Absolute_Error"], 2))

    if row["Predicted_Score"] < row["Actual_Score"]:
        print("Observation: Model underestimated the score.")
    else:
        print("Observation: Model overestimated the score.")

# Save five cases
challenging_cases.to_csv(
    "reports/five_challenging_cases.csv",
    index=False
)

print("\nReport saved:")
print("reports/five_challenging_cases.csv")

print("\n========== ANALYSIS COMPLETE ==========")
