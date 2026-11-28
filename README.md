

\# AI Resume Matcher



\## Project Overview



The AI Resume Matcher is a machine learning-based application that evaluates candidate-job suitability using resume information and job descriptions.



It analyzes skills, experience, seniority, and contextual relevance to generate a suitability score and explain the matching results.



\## Objectives



\- Evaluate candidate-job suitability using machine learning.

\- Extract skills from resumes and job descriptions.

\- Compare candidate experience with job requirements.

\- Identify matched and missing extracted job skills.

\- Generate an interpretable suitability score.

\- Provide a simple web interface for resume analysis.



\## Technologies Used



\- Python

\- Pandas and NumPy

\- Scikit-learn

\- Matplotlib and Seaborn

\- Flask

\- PDFPlumber

\- HTML and CSS

\- Joblib



\## Dataset



Dataset: Role Radar Dataset



Source:

https://huggingface.co/datasets/oksomu/role-radar-dataset



The project uses synthetic candidate profiles, scraped job records, candidate-job pairs, and associated suitability labels.



The labels are AI-generated and should be treated as weak supervision rather than verified hiring outcomes.



\## Project Workflow



1\. Dataset collection and inspection.

2\. Data cleaning and preparation.

3\. Exploratory data analysis.

4\. Feature engineering.

5\. Training and evaluation of multiple regression models.

6\. Hyperparameter tuning.

7\. Resume-job prediction implementation.

8\. Flask web application development.

9\. Automated testing.



\## Machine Learning Models



The following models were evaluated:



| Model | MAE | RMSE | R² |

|---|---:|---:|---:|

| Dummy Regressor | 6.519 | 7.654 | -0.005 |

| Linear Regression | 5.798 | 6.930 | 0.176 |

| Random Forest | 5.514 | 6.701 | 0.230 |

| Gradient Boosting | 5.567 | 6.655 | 0.241 |

| Tuned Gradient Boosting | 5.552 | 6.637 | 0.245 |



The tuned Gradient Boosting model was selected based on its overall evaluation results.



\## Important Features



\- Skill overlap

\- Matched skill count

\- Required skill count

\- Candidate experience

\- Required experience

\- Experience difference

\- Candidate seniority

\- Job seniority

\- Seniority difference

\- Domain match



\## Feature Importance



The most influential features in the Random Forest feature-importance analysis were:



1\. Skill overlap

2\. Seniority difference

3\. Required skill count

4\. Matched skill count

5\. Required experience



\## Application Features



\- Upload resume in PDF format.

\- Enter resume text manually.

\- Paste a job description.

\- Generate a suitability score from 0 to 100.

\- Display Suitable, Partially Suitable, or Unsuitable.

\- Display matched and missing extracted job skills.

\- Provide experience and qualification assessments.

\- Display an explanation of the prediction.



\## How to Run



\### 1. Clone the repository



```bash

git clone YOUR\_GITHUB\_REPOSITORY\_URL

cd CampusPe\_ResumeMatcher

```



\### 2. Create and activate a virtual environment



```bash

python -m venv venv

```



Windows:



```bash

venv\\Scripts\\activate

```



\### 3. Install dependencies



```bash

pip install -r requirements.txt

```



\### 4. Run the application



```bash

python app.py

```



\### 5. Open in your browser



```text

http://127.0.0.1:5000

```



\## Run Automated Tests



```bash

python -m unittest tests.test\_predict -v

```



\## Limitations



\- The dataset contains synthetic and AI-generated labels.

\- Predictions may not represent actual recruitment outcomes.

\- Skill extraction depends on a predefined skill dictionary.

\- Unrecognized experience requirements may be treated as zero.

\- Domain matching is based on limited keyword rules.

\- Qualification assessment uses basic text matching and does not verify degree equivalence.

\- The model does not establish whether a candidate will perform successfully in a real job.

\- Some job categories have limited test examples.



\## Responsible AI



The application is intended as a decision-support tool.



It should not independently determine hiring decisions. Human review is necessary, and predictions may contain errors or reflect biases present in the training data.



\## Disclaimer



This project was developed for academic and educational purposes.



