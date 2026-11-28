
import json
import os
import pandas as pd

DATA_DIR = "data/role_radar"


def load_json(filename):
    path = os.path.join(DATA_DIR, filename)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# Load datasets
jobs = pd.DataFrame(load_json("scraped_jobs.json"))

phase2_pairs = pd.DataFrame(load_json("phase2_pairs.json"))
phase2_labels = pd.DataFrame(load_json("phase2_labels.json"))

phase3_pairs = pd.DataFrame(load_json("phase3_pairs.json"))
phase3_labels = pd.DataFrame(load_json("phase3_labels.json"))

gold = pd.DataFrame(load_json("gold_labels.json"))


# ======================================
# 1. INVESTIGATE DUPLICATE JOB IDS
# ======================================

print("\n========== DUPLICATE JOB INVESTIGATION ==========")

duplicates = jobs[jobs.duplicated("id", keep=False)]

print("Total duplicate job records:", len(duplicates))
print("Unique duplicated job IDs:", duplicates["id"].nunique())

if not duplicates.empty:
    print("\nDuplicate job examples:")
    print(
        duplicates[["id", "title", "company", "location"]]
        .head(20).to_string(index=False)
    )


# ======================================
# 2. INVESTIGATE PHASE 2 UNMATCHED PAIRS
# ======================================

print("\n========== PHASE 2 UNMATCHED PAIRS ==========")

p2_pair_ids = set(phase2_pairs["pair_id"])
p2_label_ids = set(phase2_labels["pair_id"])

p2_unmatched = p2_pair_ids - p2_label_ids

print("Pairs without labels:", len(p2_unmatched))
print("Examples:", list(p2_unmatched)[:15])


# ======================================
# 3. INVESTIGATE PHASE 3 UNMATCHED LABELS
# ======================================

print("\n========== PHASE 3 UNMATCHED LABELS ==========")

p3_pair_ids = set(phase3_pairs["pair_id"])
p3_label_ids = set(phase3_labels["pair_id"])

p3_unmatched = p3_label_ids - p3_pair_ids

print("Labels without pairs:", len(p3_unmatched))
print("Examples:", list(p3_unmatched)[:20])


# ======================================
# 4. CHECK PAIR ID OVERLAP
# ======================================

print("\n========== PHASE 2 / PHASE 3 OVERLAP ==========")

print("Common pair IDs:",
      len(p2_pair_ids & p3_pair_ids))

print("Phase 2 only:",
      len(p2_pair_ids - p3_pair_ids))

print("Phase 3 only:",
      len(p3_pair_ids - p2_pair_ids))


# ======================================
# 5. INVESTIGATE GOLD LABELS
# ======================================

print("\n========== GOLD LABEL INVESTIGATION ==========")

gold_ids = set(gold["pair_id"])

print("Gold labels:", len(gold_ids))

print("Gold IDs in Phase 2:",
      len(gold_ids & p2_pair_ids))

print("Gold IDs in Phase 3:",
      len(gold_ids & p3_pair_ids))

print("Gold IDs in both phases:",
      len(gold_ids & p2_pair_ids & p3_pair_ids))

print("Gold IDs in neither phase:",
      len(gold_ids - (p2_pair_ids | p3_pair_ids)))

print("\nGold label columns:")
print(gold.columns.tolist())

if "review_status" in gold.columns:
    print("\nGold review status:")
    print(gold["review_status"].value_counts(dropna=False))

if "strategy" in gold.columns:
    print("\nGold strategy:")
    print(gold["strategy"].value_counts(dropna=False))


# ======================================
# 6. CHECK PHASE 3 LABEL SCORE RANGE
# ======================================

print("\n========== PHASE 3 LABEL SCORES ==========")

print(phase3_labels["composite"].describe())

print("\nPhase 3 label examples:")
print(
    phase3_labels[
        ["pair_id", "composite", "label_source", "confidence"]
    ].head(10).to_string(index=False)
)


print("\n========== INVESTIGATION COMPLETE ==========")
