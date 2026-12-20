# Student Performance Analysis & Prediction with AI Recommendation Agent

Final year project: B.Sc. Artificial Intelligence and Machine Learning
Domain: Data Analysis | Language: Python | App: Streamlit

## What this project does
- Analyses student **marks, attendance, study hours**
- **Predicts** final marks with Linear Regression and Random Forest
- Groups students with **K-Means**
- **AI Recommendation Agent** finds weak subjects and gives personalized study suggestions
- Shows everything in a **web app**

## Folder structure
```
StudentProject/
├── generate_data.py    Step 1  create sample dataset (data/students_raw.csv)
├── preprocess.py       Step 2  clean data          (data/students_clean.csv)
├── analysis.py         Step 3-4 EDA + charts       (charts/*.png)
├── train_model.py      Step 5  ML models + K-Means (models/*.pkl)
├── recommender.py      Step 6  recommendation agent (rule-based)
├── app.py              Step 7  Streamlit web app
├── run_all.py          runs steps 1-5 in one go
└── requirements.txt
```

## How to run (Windows)
1. Install Python 3.10+ (tick "Add Python to PATH") and VS Code
2. Open this folder in VS Code → Terminal → New Terminal
3. Install libraries:
   ```
   pip install -r requirements.txt
   ```
4. Build data + models (one command):
   ```
   python run_all.py
   ```
5. Start the app:
   ```
   streamlit run app.py
   ```
   Browser opens at http://localhost:8501

## Using your own (real) dataset
Make a CSV named `data/students_raw.csv` with these columns, then skip `generate_data.py`:
`student_id, attendance, study_hours, maths, science, english, computer, social, final_marks`
(Change the subject names in `recommender.py`, `analysis.py`, `train_model.py` if yours differ.)

## Methodology (matches the project notes)
1. Data collection: marks, attendance, study hours
2. Data preprocessing: missing values, duplicates, inconsistent values
3. Exploratory data analysis: patterns, subject-wise weakness, attendance/study-hour relationships
4. Data visualization: Matplotlib and Seaborn
5. Machine learning: Linear Regression, Random Forest
6. AI recommendation agent: weak subjects and study suggestions
7. Result generation: prediction, analysis and recommendations in the app

## Algorithms
| Technique | Purpose |
|---|---|
| Linear Regression | Student marks prediction |
| Random Forest Regressor | Performance prediction using multiple student features |
| Correlation Analysis | Relationship between marks, attendance, study hours |
| K-Means Clustering | Group similar student performance patterns |
| Rule-based | Identify weak subjects and improvement areas |

## Results (sample data)
- Linear Regression: R² 0.75, MAE 3.5
- Random Forest: R² 0.70, MAE 3.9
- Best model used by the app: Linear Regression
- Note: the dataset is synthetic (generated), so state this honestly in your report, or replace it with real data.
