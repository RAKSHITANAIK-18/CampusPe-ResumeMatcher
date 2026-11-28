
import json
import os
import pandas as pd

# Dataset directory
DATA_DIR = "data/role_radar"


# Load JSON files
def load_json(filename):
    path = os.path.join(DATA_DIR, filename)

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# Load datasets
profiles = pd.DataFrame(load_json("synthetic_profiles.json"))
jobs = pd.DataFrame(load_json("scraped_jobs.json"))

phase2_pairs = pd.DataFrame(load_json("phase2_pairs.json"))
phase2_labels = pd.DataFrame(load_json("phase2_labels.json"))

phase3_pairs = pd.DataFrame(load_json("phase3_pairs.json"))
phase3_labels = pd.DataFrame(load_json("phase3_labels.json"))

gold_labels = pd.DataFrame(load_json("gold_labels.json"))


# ==========================================
# 1. DATASET COUNTS
# ==========================================

print("\n========== DATASET COUNTS ==========")

print("Profiles:", len(profiles))
print("Jobs:", len(jobs))
print("Phase 2 pairs:", len(phase2_pairs))
print("Phase 2 labels:", len(phase2_labels))
print("Phase 3 pairs:", len(phase3_pairs))
print("Phase 3 labels:", len(phase3_labels))
print("Gold labels:", len(gold_labels))


# ==========================================
# 2. DUPLICATE ANALYSIS
# ==========================================

print("\n========== DUPLICATE ANALYSIS ==========")

print("Duplicate profile IDs:",
      profiles["profile_id"].duplicated().sum())

print("Duplicate job IDs:",
      jobs["id"].duplicated().sum())

print("Duplicate Phase 2 pair IDs:",
      phase2_pairs["pair_id"].duplicated().sum())

print("Duplicate Phase 3 pair IDs:",
      phase3_pairs["pair_id"].duplicated().sum())

print("Duplicate Phase 2 label IDs:",
      phase2_labels["pair_id"].duplicated().sum())

print("Duplicate Phase 3 label IDs:",
      phase3_labels["pair_id"].duplicated().sum())

print("Duplicate Gold label IDs:",
      gold_labels["pair_id"].duplicated().sum())


# ==========================================
# 3. MISSING VALUE ANALYSIS
# ==========================================

print("\n========== MISSING VALUE ANALYSIS ==========")

datasets = {
    "Profiles": profiles,
    "Jobs": jobs,
    "Phase 2 pairs": phase2_pairs,
    "Phase 2 labels": phase2_labels,
    "Phase 3 pairs": phase3_pairs,
    "Phase 3 labels": phase3_labels,
    "Gold labels": gold_labels
}

for name, df in datasets.items():

    print("\n", name)

    print("Missing values:")
    print(df.isnull().sum().to_string())

    print("Total missing values:", df.isnull().sum().sum())


# ==========================================
# 4. LABEL DISTRIBUTION
# ==========================================

print("\n========== LABEL DISTRIBUTION ==========")

for name, df in [
    ("Phase 2", phase2_labels),
    ("Phase 3", phase3_labels),
    ("Gold", gold_labels)
]:

    print("\n", name)

    print("Composite score statistics:")
    print(df["composite"].describe())

    if "confidence" in df.columns:

        print("\nConfidence distribution:")
        print(df["confidence"].value_counts(dropna=False))

    if "label_source" in df.columns:

        print("\nLabel source distribution:")
        print(df["label_source"].value_counts(dropna=False))


# ==========================================
# 5. PAIR TYPE DISTRIBUTION
# ==========================================

print("\n========== PAIR TYPE DISTRIBUTION ==========")

print("\nPhase 2:")
print(phase2_pairs["pair_type"].value_counts(dropna=False))

print("\nPhase 3:")
print(phase3_pairs["pair_type"].value_counts(dropna=False))


# ==========================================
# 6. CANDIDATE AND JOB REFERENCE CHECK
# ==========================================

print("\n========== DATA RELATIONSHIP CHECKS ==========")

profile_ids = set(profiles["profile_id"])
job_ids = set(jobs["id"])

for name, pairs in [
    ("Phase 2", phase2_pairs),
    ("Phase 3", phase3_pairs)
]:

    print("\n", name)

    unknown_profiles = (
        ~pairs["profile_id"].isin(profile_ids)
    ).sum()

    unknown_jobs = (
        ~pairs["job_id"].isin(job_ids)
    ).sum()

    print("Unknown profile references:", unknown_profiles)
    print("Unknown job references:", unknown_jobs)


# ==========================================
# 7. PAIR AND LABEL CONSISTENCY
# ==========================================

print("\n========== PAIR AND LABEL CONSISTENCY ==========")

for name, pairs, labels in [
    ("Phase 2", phase2_pairs, phase2_labels),
    ("Phase 3", phase3_pairs, phase3_labels)
]:

    pair_ids = set(pairs["pair_id"])
    label_ids = set(labels["pair_id"])

    print("\n", name)

    print("Pairs without labels:",
          len(pair_ids - label_ids))

    print("Labels without pairs:",
          len(label_ids - pair_ids))

    print("Matching pair-label records:",
          len(pair_ids & label_ids))


# ==========================================
# 8. GOLD LABEL CHECK
# ==========================================

print("\n========== GOLD LABEL CHECK ==========")

phase2_ids = set(phase2_pairs["pair_id"])
phase3_ids = set(phase3_pairs["pair_id"])

gold_ids = set(gold_labels["pair_id"])

print("Gold labels matching Phase 2:",
      len(gold_ids & phase2_ids))

print("Gold labels matching Phase 3:",
      len(gold_ids & phase3_ids))

print("Gold labels not found in either pair dataset:",
      len(gold_ids - (phase2_ids | phase3_ids)))


# ==========================================
# 9. FINAL SUMMARY
# ==========================================

print("\n========== ANALYSIS COMPLETE ==========")

print("Dataset quality inspection completed.")
print("Original JSON files were not modified.")
