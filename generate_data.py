"""
Step 1: DATA COLLECTION
-----------------------
Creates a sample student academic dataset (marks, attendance, study hours).
If you have a real dataset (from your college / Kaggle), save it as
data/students_raw.csv with the same column names and skip this script.

Run:  python generate_data.py
"""
import os
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
N = 500

os.makedirs("data", exist_ok=True)

attendance = np.clip(rng.normal(78, 12, N), 40, 100)
study_hours = np.clip(rng.normal(3.0, 1.3, N), 0.5, 8)

# "ability" is a hidden factor so marks are realistic and not perfectly linear
ability = rng.normal(0, 1, N)

def subject_marks(base_shift):
    marks = (
        20
        + 0.30 * attendance
        + 5.0 * study_hours
        + 6.0 * ability
        + base_shift
        + rng.normal(0, 6, N)
    )
    return np.clip(marks, 5, 100)

df = pd.DataFrame(
    {
        "student_id": [f"S{1000 + i}" for i in range(N)],
        "attendance": attendance.round(1),
        "study_hours": study_hours.round(1),
        "maths": subject_marks(-6).round(0),
        "science": subject_marks(-2).round(0),
        "english": subject_marks(2).round(0),
        "computer": subject_marks(4).round(0),
        "social": subject_marks(0).round(0),
    }
)

subjects = ["maths", "science", "english", "computer", "social"]
# final_marks = end-semester exam score. It depends on the internal subject marks,
# attendance and study hours, plus real-life randomness (so the model is not "too perfect").
df["final_marks"] = (
    0.65 * df[subjects].mean(axis=1)
    + 0.12 * df["attendance"]
    + 1.8 * df["study_hours"]
    + rng.normal(0, 4.5, N)
    + 4
).clip(0, 100).round(1)

# ---- Make the data a little "dirty" on purpose (so preprocessing is meaningful) ----
# 1. missing values
for col in ["attendance", "study_hours", "maths", "science", "english"]:
    idx = rng.choice(N, size=int(0.03 * N), replace=False)
    df.loc[idx, col] = np.nan

# 2. inconsistent values (attendance > 100, negative study hours)
df.loc[rng.choice(N, 4, replace=False), "attendance"] = 105
df.loc[rng.choice(N, 3, replace=False), "study_hours"] = -2

# 3. duplicate rows
df = pd.concat([df, df.sample(10, random_state=1)], ignore_index=True)

df.to_csv("data/students_raw.csv", index=False)
print(f"Saved data/students_raw.csv  ->  {df.shape[0]} rows, {df.shape[1]} columns")
print(df.head())
