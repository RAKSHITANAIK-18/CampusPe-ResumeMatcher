
import pandas as pd
import matplotlib.pyplot as plt
import os

DATA_FILE = "data/cleaned_training_data.csv"
OUTPUT_DIR = "reports/eda"

os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv(DATA_FILE)

print("\n========== EXPLORATORY DATA ANALYSIS ==========")

# 1. Dataset overview
print("\n1. DATASET OVERVIEW")
print("Total records:", len(df))
print("Total columns:", len(df.columns))

# 2. Composite score distribution
print("\n2. COMPOSITE SCORE")
print(df["composite"].describe())

plt.figure(figsize=(8, 5))
plt.hist(df["composite"], bins=15, edgecolor="black")
plt.title("Distribution of Resume-Job Matching Scores")
plt.xlabel("Composite Score")
plt.ylabel("Number of Records")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "score_distribution.png"))
plt.close()

# 3. Pair type distribution
print("\n3. PAIR TYPE DISTRIBUTION")
print(df["pair_type"].value_counts())

df["pair_type"].value_counts().plot(
    kind="bar", figsize=(7, 5), edgecolor="black"
)
plt.title("Distribution of Pair Types")
plt.xlabel("Pair Type")
plt.ylabel("Count")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "pair_type_distribution.png"))
plt.close()

# 4. Profile experience distribution
print("\n4. EXPERIENCE DISTRIBUTION")
print(df["experience_years"].describe())

plt.figure(figsize=(8, 5))
plt.hist(df["experience_years"], bins=15, edgecolor="black")
plt.title("Candidate Experience Distribution")
plt.xlabel("Experience in Years")
plt.ylabel("Number of Candidates")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "experience_distribution.png"))
plt.close()

# 5. Job seniority distribution
print("\n5. JOB SENIORITY DISTRIBUTION")
print(df["seniority_level"].value_counts().head(15))

df["seniority_level"].value_counts().head(15).plot(
    kind="bar", figsize=(9, 5), edgecolor="black"
)
plt.title("Top Job Seniority Categories")
plt.xlabel("Seniority Level")
plt.ylabel("Count")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "job_seniority.png"))
plt.close()

# 6. Score by pair type
print("\n6. AVERAGE SCORE BY PAIR TYPE")
print(df.groupby("pair_type")["composite"].mean())

df.groupby("pair_type")["composite"].mean().plot(
    kind="bar", figsize=(7, 5), edgecolor="black"
)
plt.title("Average Matching Score by Pair Type")
plt.xlabel("Pair Type")
plt.ylabel("Average Composite Score")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "score_by_pair_type.png"))
plt.close()

print("\nEDA charts saved in:", OUTPUT_DIR)
print("\n========== EDA ANALYSIS COMPLETE ==========")
