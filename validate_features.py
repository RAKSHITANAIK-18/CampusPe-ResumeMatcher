
import pandas as pd

df = pd.read_csv("data/feature_engineered_data.csv")

print("\n========== FEATURE QUALITY VALIDATION ==========")

print("\n1. DOMAIN MATCH DISTRIBUTION")
print(df["domain_match"].value_counts(dropna=False))

print("\n2. SENIORITY LEVEL DISTRIBUTION")
print("Candidate seniority:")
print(df["candidate_seniority_level"].value_counts())

print("\nJob seniority:")
print(df["job_seniority_level"].value_counts())

print("\n3. SKILL OVERLAP STATISTICS")
print(df["skill_overlap"].describe())

print("\nRecords with zero skill overlap:",
      (df["skill_overlap"] == 0).sum())

print("\n4. REQUIRED EXPERIENCE STATISTICS")
print(df["required_experience"].describe())

print("\nRecords with no extracted experience:",
      (df["required_experience"] == 0).sum())

print("\n5. TARGET SCORE DISTRIBUTION")
print(df["composite"].describe())

print("\n6. FEATURE CORRELATION WITH TARGET")
print(
    df.corr(numeric_only=True)["composite"]
    .sort_values(ascending=False)
)

print("\n========== VALIDATION COMPLETE ==========")
