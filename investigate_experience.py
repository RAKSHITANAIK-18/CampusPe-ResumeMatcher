
import pandas as pd
import re

df = pd.read_csv("data/cleaned_training_data.csv")
features = pd.read_csv("data/feature_engineered_data.csv")

print("\n========== EXPERIENCE EXTRACTION INVESTIGATION ==========")

problem_rows = features[
    features["required_experience"] >= 100
]

print("Suspicious records:", len(problem_rows))

for index in problem_rows.index[:10]:

    description = str(df.loc[index, "description"])

    print("\n--------------------------------------")
    print("Job title:", df.loc[index, "title"])
    print("Extracted experience:",
          features.loc[index, "required_experience"])

    matches = re.finditer(
        r"(\d+)\s*\+\s*years?",
        description,
        re.IGNORECASE
    )

    for match in matches:
        start = max(0, match.start() - 80)
        end = min(len(description), match.end() + 80)

        print("Matched text:")
        print(description[start:end].replace("\n", " "))

print("\n========== INVESTIGATION COMPLETE ==========")
