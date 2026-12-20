"""
Step 5: MACHINE LEARNING
------------------------
- Linear Regression and Random Forest Regressor predict final marks
- K-Means groups students with similar performance patterns
- Best model + clustering are saved in models/ for the app to use

Run:  python train_model.py
"""
import json
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SUBJECTS = ["maths", "science", "english", "computer", "social"]
FEATURES = ["attendance", "study_hours"] + SUBJECTS

os.makedirs("models", exist_ok=True)
df = pd.read_csv("data/students_clean.csv")

X = df[FEATURES]
y = df["final_marks"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ---------------- Model 1: Linear Regression ----------------
lr = LinearRegression().fit(X_train, y_train)
lr_pred = lr.predict(X_test)

# ---------------- Model 2: Random Forest Regressor ----------------
rf = RandomForestRegressor(n_estimators=200, random_state=42).fit(X_train, y_train)
rf_pred = rf.predict(X_test)

results = {
    "Linear Regression": {
        "R2": round(r2_score(y_test, lr_pred), 4),
        "MAE": round(mean_absolute_error(y_test, lr_pred), 3),
        "RMSE": round(float(np.sqrt(np.mean((y_test - lr_pred) ** 2))), 3),
    },
    "Random Forest": {
        "R2": round(r2_score(y_test, rf_pred), 4),
        "MAE": round(mean_absolute_error(y_test, rf_pred), 3),
        "RMSE": round(float(np.sqrt(np.mean((y_test - rf_pred) ** 2))), 3),
    },
}

print("=== Model comparison (20% test data) ===")
print(pd.DataFrame(results).T)

best_name = max(results, key=lambda k: results[k]["R2"])
best_model = lr if best_name == "Linear Regression" else rf
print(f"\nBest model: {best_name}")

# Feature importance (Random Forest)
importance = pd.Series(rf.feature_importances_, index=FEATURES).sort_values(ascending=False)
print("\n=== Random Forest feature importance ===")
print(importance.round(3))

# ---------------- K-Means clustering ----------------
cluster_features = ["attendance", "study_hours", "final_marks"]
scaler = StandardScaler().fit(df[cluster_features])
km = KMeans(n_clusters=3, random_state=42, n_init=10).fit(scaler.transform(df[cluster_features]))
df["cluster"] = km.labels_

# Name clusters by their average marks: lowest = "At-Risk", middle = "Average", highest = "High Performer"
order = df.groupby("cluster")["final_marks"].mean().sort_values().index.tolist()
names = ["At-Risk Group", "Average Group", "High-Performer Group"]
cluster_names = {int(c): names[i] for i, c in enumerate(order)}
df["cluster_name"] = df["cluster"].map(cluster_names)
print("\n=== K-Means groups ===")
print(df.groupby("cluster_name")[cluster_features].mean().round(1))
print(df["cluster_name"].value_counts())

# ---------------- Save everything ----------------
joblib.dump(best_model, "models/best_model.pkl")
joblib.dump(rf, "models/random_forest.pkl")
joblib.dump(lr, "models/linear_regression.pkl")
joblib.dump({"kmeans": km, "scaler": scaler, "names": cluster_names,
             "features": cluster_features}, "models/kmeans.pkl")

meta = {
    "features": FEATURES,
    "best_model": best_name,
    "results": results,
    "feature_importance": importance.round(4).to_dict(),
    "subject_average": df[SUBJECTS].mean().round(2).to_dict(),
}
with open("models/meta.json", "w") as f:
    json.dump(meta, f, indent=2)

df.to_csv("data/students_clustered.csv", index=False)
print("\nSaved: models/best_model.pkl, kmeans.pkl, meta.json, data/students_clustered.csv")
