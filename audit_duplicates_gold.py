
import json
import os
import pandas as pd

DATA_DIR = "data/role_radar"


def load_json(filename):
    with open(os.path.join(DATA_DIR, filename),
              "r", encoding="utf-8") as f:
        return json.load(f)


jobs = pd.DataFrame(load_json("scraped_jobs.json"))
profiles = pd.DataFrame(load_json("synthetic_profiles.json"))
gold = pd.DataFrame(load_json("gold_labels.json"))

phase2 = pd.DataFrame(load_json("phase2_pairs.json"))
phase3 = pd.DataFrame(load_json("phase3_pairs.json"))


# ======================================
# 1. DUPLICATE JOB CONTENT CHECK
# ======================================

print("\n========== DUPLICATE JOB CONTENT ==========")

duplicate_jobs = jobs[
    jobs.duplicated("id", keep=False)
].copy()

conflicting_ids = []

for job_id, group in duplicate_jobs.groupby("id"):

    fields = ["title", "company", "location", "description"]

    conflicts = []

    for field in fields:
        if group[field].nunique(dropna=False) > 1:
            conflicts.append(field)

    if conflicts:
        conflicting_ids.append(job_id)

print("Duplicate job IDs:", duplicate_jobs["id"].nunique())
print("Conflicting duplicate job IDs:", len(conflicting_ids))
print("Identical-content duplicate IDs:",
      duplicate_jobs["id"].nunique() - len(conflicting_ids))

print("\nConflicting job examples:")

for job_id in conflicting_ids[:10]:
    print("\nJob ID:", job_id)

    print(
        duplicate_jobs[
            duplicate_jobs["id"] == job_id
        ][["title", "company", "location"]].to_string(index=False)
    )


# ======================================
# 2. GOLD LABEL REFERENCE CHECK
# ======================================

print("\n========== GOLD LABEL REFERENCES ==========")

profile_ids = set(profiles["profile_id"].astype(str))
job_ids = set(jobs["id"].astype(str))

phase2_ids = set(phase2["pair_id"])
phase3_ids = set(phase3["pair_id"])

for _, row in gold.iterrows():

    pair_id = str(row["pair_id"])

    try:
        profile_id, job_id = pair_id.split("_", 1)

        profile_exists = profile_id in profile_ids
        job_exists = job_id in job_ids

        print(
            pair_id,
            "| Profile:", profile_exists,
            "| Job:", job_exists,
            "| Phase 2:", pair_id in phase2_ids,
            "| Phase 3:", pair_id in phase3_ids
        )

    except ValueError:
        print("Invalid pair ID:", pair_id)


# ======================================
# 3. GOLD REVIEW STATUS
# ======================================

print("\n========== GOLD REVIEW STATUS ==========")

print(gold["review_status"].value_counts(dropna=False))

print("\nGold label score distribution:")
print(gold["composite"].describe())


# ======================================
# 4. DATASET DOCUMENTATION
# ======================================

print("\n========== DATASET DOCUMENTATION ==========")

readme = os.path.join(DATA_DIR, "README.md")

if os.path.exists(readme):

    with open(readme, "r", encoding="utf-8") as f:
        print(f.read()[:10000])

else:
    print("README.md not found in dataset folder.")


print("\n========== AUDIT COMPLETE ==========")
