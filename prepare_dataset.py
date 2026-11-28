
import json
import os
import pandas as pd

DATA_DIR = "data/role_radar"
OUTPUT_FILE = "data/cleaned_training_data.csv"


def load_json(filename):
    path = os.path.join(DATA_DIR, filename)

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# Load original data
profiles = pd.DataFrame(
    load_json("synthetic_profiles.json")
)

jobs = pd.DataFrame(
    load_json("scraped_jobs.json")
)

pairs = pd.DataFrame(
    load_json("phase2_pairs.json")
)

labels = pd.DataFrame(
    load_json("phase2_labels.json")
)


print("\n========== DATASET PREPARATION ==========")

print("Original profiles:", len(profiles))
print("Original jobs:", len(jobs))
print("Original Phase 2 pairs:", len(pairs))
print("Original Phase 2 labels:", len(labels))


# Remove duplicate job IDs
jobs = jobs.drop_duplicates(
    subset="id",
    keep="first"
)

print("Unique jobs after cleaning:", len(jobs))


# Join pairs with their labels
data = pairs.merge(
    labels,
    on="pair_id",
    how="inner",
    validate="one_to_one"
)

print("Matched pairs and labels:", len(data))


# Connect candidate profiles
data["profile_id"] = data["profile_id"].astype(str)
profiles["profile_id"] = profiles["profile_id"].astype(str)

data = data.merge(
    profiles,
    on="profile_id",
    how="left",
    validate="many_to_one"
)


# Connect job descriptions
data = data.merge(
    jobs,
    left_on="job_id",
    right_on="id",
    how="left",
    validate="many_to_one"
)


# Check missing references
print("\n========== REFERENCE CHECK ==========")

print("Missing profile records:",
      data["roles"].isna().sum())

print("Missing job records:",
      data["description"].isna().sum())


# Select useful columns
selected_columns = [
    "pair_id",
    "profile_id",
    "job_id",
    "pair_type",
    "roles",
    "skills_primary",
    "skills_secondary",
    "experience_years",
    "seniority",
    "domains",
    "preferences",
    "dealbreakers",
    "title",
    "description",
    "seniority_level",
    "employment_type",
    "job_function",
    "industry",
    "location",
    "role_family_hint",
    "domain_hint",
    "experience_years_hint",
    "skills",
    "seniority",
    "domain",
    "location",
    "composite",
    "overqualified",
    "matches",
    "gaps",
    "confidence"
]

# Resolve duplicate column names created by merging.
# Keep candidate seniority and label seniority separately.
data = data.rename(columns={
    "seniority_x": "profile_seniority",
    "seniority_y": "label_seniority",
    "location_x": "profile_location",
    "location_y": "label_location"
})

selected_columns = [
    col for col in selected_columns
    if col in data.columns
]

# Use the renamed columns
if "profile_seniority" in data.columns:
    selected_columns.append("profile_seniority")

if "label_seniority" in data.columns:
    selected_columns.append("label_seniority")

if "profile_location" in data.columns:
    selected_columns.append("profile_location")

if "label_location" in data.columns:
    selected_columns.append("label_location")

# Remove repeated column names
selected_columns = list(dict.fromkeys(selected_columns))

cleaned = data[selected_columns].copy()

# Save cleaned dataset
cleaned.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8"
)

print("\n========== FINAL DATASET ==========")

print("Final records:", len(cleaned))
print("Final columns:", len(cleaned.columns))
print("Saved to:", OUTPUT_FILE)

print("\nComposite score statistics:")
print(cleaned["composite"].describe())

print("\nFirst five records:")
print(cleaned[
    ["pair_id", "title", "composite"]
].head().to_string(index=False))

print("\nDATASET PREPARATION COMPLETE")
