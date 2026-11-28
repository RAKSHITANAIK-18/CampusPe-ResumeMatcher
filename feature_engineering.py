
import pandas as pd
import ast
import re

# ==========================================
# LOAD CLEANED DATASET
# ==========================================

df = pd.read_csv("data/cleaned_training_data.csv")


# ==========================================
# PARSE LIST FIELDS
# ==========================================

def parse_list(value):
    try:
        result = ast.literal_eval(str(value))
        if isinstance(result, list):
            return result
        return []
    except (ValueError, SyntaxError):
        return []


# ==========================================
# SKILL EXTRACTION
# ==========================================

SKILL_LIST = [
    "python", "java", "javascript", "typescript",
    "react", "angular", "node.js", "django", "flask",
    "html", "css", "sql", "postgresql", "mysql",
    "mongodb", "aws", "azure", "gcp", "docker",
    "kubernetes", "git", "linux", "machine learning",
    "deep learning", "tensorflow", "pytorch",
    "pandas", "numpy", "scikit-learn", "rest api",
    "microservices", "terraform", "redis", "kafka",
    "graphql", "c++", "c"
]


def extract_skills(text):
    text = str(text).lower()
    found_skills = []

    for skill in SKILL_LIST:
        pattern = r"(?<![a-z0-9+#])" + re.escape(skill) + r"(?![a-z0-9+#])"

        if re.search(pattern, text):
            found_skills.append(skill)

    return list(set(found_skills))


# ==========================================
# EXPERIENCE EXTRACTION - CORRECTED
# ==========================================

def extract_required_experience(text):
    text = str(text).lower()

    patterns = [
        r"(\d+)\s*[-–]\s*(\d+)\s*years?",
        r"(\d+)\s*\+\s*years?",
        r"minimum of\s*(\d+)\s*years?",
        r"at least\s*(\d+)\s*years?",
        r"(\d+)\s*years?\s+of\s+experience"
    ]

    for pattern in patterns:
        matches = re.findall(pattern, text)

        for match in matches:
            if isinstance(match, tuple):
                value = int(match[0])
            else:
                value = int(match)

            # Ignore unrealistic experience values
            if 0 <= value <= 30:
                return value

    return 0


# ==========================================
# SENIORITY MAPPING
# ==========================================

seniority_map = {
    "intern": 1,
    "entry": 1,
    "junior": 2,
    "associate": 2,
    "mid": 3,
    "mid-senior": 4,
    "senior": 4,
    "staff": 5,
    "lead": 5,
    "director": 6,
    "executive": 7
}


def get_seniority(value):
    value = str(value).lower()

    if "not applicable" in value or value in ["nan", "none", ""]:
        return -1

    for key, level in seniority_map.items():
        if key in value:
            return level

    return -1


# ==========================================
# FEATURE ENGINEERING
# ==========================================

features = []

for _, row in df.iterrows():

    # Candidate skills
    primary_skills = parse_list(row.get("skills_primary", ""))
    secondary_skills = parse_list(row.get("skills_secondary", ""))

    candidate_text = " ".join(
        str(skill) for skill in primary_skills + secondary_skills
    )

    candidate_skills = set(extract_skills(candidate_text))

    # Job skills
    job_description = str(row.get("description", ""))
    job_skills = set(extract_skills(job_description))

    # Skill matching
    matched_skills = candidate_skills.intersection(job_skills)

    if len(job_skills) > 0:
        skill_overlap = len(matched_skills) / len(job_skills)
    else:
        skill_overlap = 0

    # Experience
    experience_years = pd.to_numeric(
        row.get("experience_years", 0), errors="coerce"
    )

    if pd.isna(experience_years):
        experience_years = 0

    required_experience = extract_required_experience(
        job_description
    )

    experience_difference = (
        experience_years - required_experience
    )

    # Domain matching
    candidate_domains = parse_list(row.get("domains", ""))
    job_industry = str(row.get("industry", "")).lower()

    domain_match = int(
        any(
            str(domain).lower() in job_industry
            or job_industry in str(domain).lower()
            for domain in candidate_domains
            if job_industry and job_industry != "nan"
        )
    )

    # Seniority
    candidate_seniority = get_seniority(
        row.get("profile_seniority", "")
    )

    job_seniority = get_seniority(
        row.get("seniority_level", "")
    )

    if candidate_seniority == -1 or job_seniority == -1:
        seniority_difference = 0
    else:
        seniority_difference = (
            candidate_seniority - job_seniority
        )

    features.append({
        "experience_years": experience_years,
        "required_experience": required_experience,
        "experience_difference": experience_difference,
        "skill_overlap": skill_overlap,
        "matched_skill_count": len(matched_skills),
        "required_skill_count": len(job_skills),
        "domain_match": domain_match,
        "candidate_seniority_level": candidate_seniority,
        "job_seniority_level": job_seniority,
        "seniority_difference": seniority_difference,
        "composite": row["composite"]
    })


# ==========================================
# SAVE FEATURE DATASET
# ==========================================

feature_df = pd.DataFrame(features)

feature_df.to_csv(
    "data/feature_engineered_data.csv",
    index=False
)

print("\n========== FEATURE ENGINEERING ==========")

print("\nGenerated features:")
print(feature_df.head().to_string(index=False))

print("\nFeature dataset shape:", feature_df.shape)

print("\nMissing values:")
print(feature_df.isnull().sum())

print("\nSaved to: data/feature_engineered_data.csv")

print("\n========== FEATURE ENGINEERING COMPLETE ==========")
