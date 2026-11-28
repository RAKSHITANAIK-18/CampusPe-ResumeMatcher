
import pandas as pd

df = pd.read_csv("data/cleaned_training_data.csv")

print("\n========== FEATURE INSPECTION ==========")

print("\nAvailable columns:")
for column in df.columns:
    print("-", column)

print("\nProfile skills examples:")
print(df[["skills_primary", "skills_secondary"]].head(3).to_string())

print("\nJob description examples:")
print(df["description"].head(2).to_string(index=False))

print("\nExperience examples:")
print(df[["experience_years", "description"]].head(5).to_string(index=False))

print("\nSeniority examples:")
print(df[["profile_seniority", "seniority_level"]].head(10).to_string(index=False))

print("\nDomain examples:")
print(df[["domains", "industry"]].head(5).to_string(index=False))

print("\n========== INSPECTION COMPLETE ==========")
