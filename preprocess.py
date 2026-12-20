"""
Step 2: DATA CLEANING & PREPROCESSING
-------------------------------------
- remove duplicates
- fix inconsistent values (attendance must be 0-100, study hours >= 0)
- fill missing values (median)

Run:  python preprocess.py
"""
import pandas as pd

SUBJECTS = ["maths", "science", "english", "computer", "social"]

df = pd.read_csv("data/students_raw.csv")
print("Raw shape            :", df.shape)
print("\nMissing values before:\n", df.isna().sum()[df.isna().sum() > 0])

# 1. Remove duplicate rows
before = len(df)
df = df.drop_duplicates()
print(f"\nDuplicates removed   : {before - len(df)}")

# 2. Correct inconsistent values
df.loc[df["attendance"] > 100, "attendance"] = 100
df.loc[df["attendance"] < 0, "attendance"] = 0
df.loc[df["study_hours"] < 0, "study_hours"] = df["study_hours"].median()
for col in SUBJECTS + ["final_marks"]:
    df[col] = df[col].clip(0, 100)

# 3. Handle missing values (median is safe against outliers)
num_cols = ["attendance", "study_hours"] + SUBJECTS + ["final_marks"]
for col in num_cols:
    df[col] = df[col].fillna(df[col].median())

# final_marks should match subjects after filling; recompute if it was missing
print("\nMissing values after :", int(df.isna().sum().sum()))

df.to_csv("data/students_clean.csv", index=False)
print("Clean shape          :", df.shape)
print("Saved data/students_clean.csv")
