
import pandas as pd

df = pd.read_csv("data/feature_engineered_data.csv")

print("\n========== EXPERIENCE VERIFICATION ==========")

print("\nRequired experience statistics:")
print(df["required_experience"].describe())

print("\nRecords with experience above 30 years:")
print((df["required_experience"] > 30).sum())

print("\nRecords with zero extracted experience:")
print((df["required_experience"] == 0).sum())

print("\nExperience frequency:")
print(df["required_experience"].value_counts().sort_index())

print("\n========== VERIFICATION COMPLETE ==========")
