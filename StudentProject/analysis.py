"""
Step 3 & 4: EXPLORATORY DATA ANALYSIS + DATA VISUALIZATION
----------------------------------------------------------
Creates charts in the charts/ folder using Matplotlib and Seaborn.

Run:  python analysis.py
"""
import os
import matplotlib
matplotlib.use("Agg")  # save charts without opening a window
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

SUBJECTS = ["maths", "science", "english", "computer", "social"]
os.makedirs("charts", exist_ok=True)
sns.set_theme(style="whitegrid")

df = pd.read_csv("data/students_clean.csv")

print("=== Dataset info ===")
print(df.describe().round(2))

# ---------- Correlation analysis ----------
corr = df[["attendance", "study_hours"] + SUBJECTS + ["final_marks"]].corr()
print("\n=== Correlation with final_marks ===")
print(corr["final_marks"].sort_values(ascending=False).round(3))

plt.figure(figsize=(8, 6))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="Blues")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("charts/1_correlation_heatmap.png", dpi=120)
plt.close()

# ---------- Attendance vs Marks ----------
plt.figure(figsize=(7, 5))
sns.regplot(data=df, x="attendance", y="final_marks",
            scatter_kws={"alpha": 0.4}, line_kws={"color": "red"})
plt.title("Attendance vs Final Marks")
plt.xlabel("Attendance (%)")
plt.ylabel("Final Marks")
plt.tight_layout()
plt.savefig("charts/2_attendance_vs_marks.png", dpi=120)
plt.close()

# ---------- Study hours vs Marks ----------
plt.figure(figsize=(7, 5))
sns.regplot(data=df, x="study_hours", y="final_marks",
            scatter_kws={"alpha": 0.4, "color": "green"}, line_kws={"color": "red"})
plt.title("Study Hours vs Final Marks")
plt.xlabel("Study Hours per Day")
plt.ylabel("Final Marks")
plt.tight_layout()
plt.savefig("charts/3_studyhours_vs_marks.png", dpi=120)
plt.close()

# ---------- Subject-wise average ----------
avg = df[SUBJECTS].mean().sort_values()
plt.figure(figsize=(7, 5))
sns.barplot(x=avg.index, y=avg.values, hue=avg.index, palette="viridis", legend=False)
plt.title("Subject-wise Average Marks")
plt.ylabel("Average Marks")
for i, v in enumerate(avg.values):
    plt.text(i, v + 0.5, f"{v:.1f}", ha="center")
plt.tight_layout()
plt.savefig("charts/4_subject_average.png", dpi=120)
plt.close()
print("\nWeakest subject on average:", avg.index[0], f"({avg.iloc[0]:.1f})")

# ---------- Final marks distribution ----------
plt.figure(figsize=(7, 5))
sns.histplot(df["final_marks"], bins=25, kde=True, color="purple")
plt.title("Distribution of Final Marks")
plt.xlabel("Final Marks")
plt.tight_layout()
plt.savefig("charts/5_marks_distribution.png", dpi=120)
plt.close()

print("\nSaved 5 charts in the charts/ folder")
