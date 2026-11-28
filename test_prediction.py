
import json
from predict import predict

# Sample resume
resume = """
Rakshita Naik
B.E. Computer Science Engineering

Skills:
Python, Java, SQL, Machine Learning,
Pandas, NumPy, Flask, Git, HTML, CSS.

Experience:
2 years of experience in software development.

Education:
Bachelor of Engineering in Computer Science.
"""

# Sample job description
job_description = """
Software Developer

Required skills:
Python, Java, SQL, Machine Learning,
React, Flask, Docker, AWS.

Minimum 3 years of experience.

Bachelor degree in Computer Science required.
"""

# Generate prediction
result = predict(resume, job_description)

print("\n========== RESUME JOB MATCHING RESULT ==========")

print(json.dumps(result, indent=4))

print("\n========== TEST COMPLETE ==========")
