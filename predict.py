
import re
import joblib
import pandas as pd

# ==========================================
# LOAD TRAINED MODEL
# ==========================================

model = joblib.load(
    "models/tuned_gradient_boosting.pkl"
)

# ==========================================
# SKILL DICTIONARY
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


# ==========================================
# SKILL EXTRACTION
# ==========================================

def extract_skills(text):

    text = str(text).lower()
    found_skills = []

    for skill in SKILL_LIST:

        pattern = (
            r"(?<![a-z0-9+#])"
            + re.escape(skill)
            + r"(?![a-z0-9+#])"
        )

        if re.search(pattern, text):
            found_skills.append(skill)

    return sorted(set(found_skills))


# ==========================================
# EXPERIENCE EXTRACTION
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

            value = int(match[0]) if isinstance(match, tuple) else int(match)

            if 0 <= value <= 30:
                return value

    return 0


# ==========================================
# SENIORITY EXTRACTION
# ==========================================

def get_seniority(text):

    value = str(text).lower()

    if value in ["nan", "none", ""] or "not applicable" in value:
        return -1

    for key, level in seniority_map.items():

        if key in value:
            return level

    return -1


# ==========================================
# EXPERIENCE FROM RESUME
# ==========================================

def extract_candidate_experience(resume):

    text = str(resume).lower()

    patterns = [
        r"(\d+)\s*\+\s*years?\s+of\s+experience",
        r"(\d+)\s+years?\s+of\s+experience",
        r"experience\s+of\s+(\d+)\s+years?"
    ]

    for pattern in patterns:

        matches = re.findall(pattern, text)

        for match in matches:

            value = int(match)

            if 0 <= value <= 50:
                return value

    return 0


# ==========================================
# PREDICTION FUNCTION
# ==========================================

def predict(resume, job_description):

    resume = str(resume)
    job_description = str(job_description)

    if not resume.strip():
        raise ValueError("Resume text cannot be empty.")

    if not job_description.strip():
        raise ValueError("Job description cannot be empty.")

    # Extract skills
    candidate_skills = set(extract_skills(resume))
    required_skills = set(extract_skills(job_description))

    matched_skills = sorted(
        candidate_skills.intersection(required_skills)
    )

    missing_skills = sorted(
        required_skills - candidate_skills
    )

    # Skill overlap
    skill_overlap = (
        len(matched_skills) / len(required_skills)
        if required_skills else 0
    )

    # Experience
    experience_years = extract_candidate_experience(resume)

    required_experience = extract_required_experience(
        job_description
    )

    experience_difference = (
        experience_years - required_experience
    )

    if required_experience == 0:
        experience_assessment = (
            "Job experience requirement not clearly identified."
        )
    elif experience_years >= required_experience:
        experience_assessment = (
            "Candidate meets the stated experience requirement."
        )
    else:
        experience_assessment = (
            "Candidate has less experience than required."
        )

    # Domain matching
    domain_keywords = [
        "software", "information technology",
        "finance", "healthcare", "manufacturing",
        "education", "marketing", "engineering",
        "data science"
    ]

    resume_lower = resume.lower()
    job_lower = job_description.lower()

    domain_match = int(
        any(
            keyword in resume_lower and keyword in job_lower
            for keyword in domain_keywords
        )
    )

    # Seniority
    candidate_seniority = get_seniority(resume)
    job_seniority = get_seniority(job_description)

    if candidate_seniority == -1 or job_seniority == -1:
        seniority_difference = 0
    else:
        seniority_difference = (
            candidate_seniority - job_seniority
        )

    # Create model input
    input_data = pd.DataFrame([{
        "experience_years": experience_years,
        "required_experience": required_experience,
        "experience_difference": experience_difference,
        "skill_overlap": skill_overlap,
        "matched_skill_count": len(matched_skills),
        "required_skill_count": len(required_skills),
        "domain_match": domain_match,
        "candidate_seniority_level": candidate_seniority,
        "job_seniority_level": job_seniority,
        "seniority_difference": seniority_difference
    }])

    # Predict score
    score = float(model.predict(input_data)[0])

    score = round(max(0, min(100, score)), 2)

    # Suitability category
    if score >= 75:
        category = "Suitable"
    elif score >= 60:
        category = "Partially Suitable"
    else:
        category = "Unsuitable"

    # Qualification assessment
    education_pattern = (
        r"\b(b\.?e\.?|b\.?tech|m\.?tech|bachelor|master|"
        r"degree|diploma|ph\.?d)\b"
    )

    resume_education = sorted(set(
        re.findall(education_pattern, resume.lower())
    ))

    job_education = sorted(set(
        re.findall(education_pattern, job_description.lower())
    ))

    if not job_education:
        qualification_assessment = (
            "No explicit education requirement identified."
        )
    elif set(resume_education).intersection(job_education):
        qualification_assessment = (
            "Some education terminology matches; verify the actual qualification."
        )
    else:
        qualification_assessment = (
            "Required qualification could not be confirmed from the resume text."
        )

    # Explanation
    explanation = (
        f"The candidate matched {len(matched_skills)} out of "
        f"{len(required_skills)} extracted job skills. "
        f"The predicted suitability score is {score}/100."
    )

    return {
        "score": score,
        "category": category,
        "matched_skills": matched_skills,
        "missing_mandatory_requirements": missing_skills,
        "experience_assessment": experience_assessment,
        "qualification_assessment": qualification_assessment,
        "explanation": explanation
    }
