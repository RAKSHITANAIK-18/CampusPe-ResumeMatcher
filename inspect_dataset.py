
import json
import os

DATA_DIR = "data/role_radar"

files = [
    "synthetic_profiles.json",
    "scraped_jobs.json",
    "phase2_pairs.json",
    "phase2_labels.json",
    "phase3_pairs.json",
    "phase3_labels.json",
    "gold_labels.json",
    "benchmarks.json"
]

for filename in files:

    filepath = os.path.join(DATA_DIR, filename)

    print("\n" + "=" * 60)
    print("FILE:", filename)
    print("=" * 60)

    with open(filepath, "r", encoding="utf-8") as file:
        data = json.load(file)

    print("Data type:", type(data).__name__)
    print("Total records:", len(data))

    if isinstance(data, list) and len(data) > 0:
        sample = data[0]

    elif isinstance(data, dict) and len(data) > 0:
        first_key = next(iter(data))
        sample = data[first_key]

    else:
        sample = data

    if isinstance(sample, dict):
        print("Fields:", list(sample.keys()))
        print("Sample record:")
        print(json.dumps(sample, indent=2, ensure_ascii=False)[:1500])

    else:
        print("Sample:", str(sample)[:1500])
