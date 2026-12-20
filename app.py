"""
Step 7: RESULT GENERATION (Streamlit web app)
---------------------------------------------
Run:  streamlit run app.py
"""
import json
import os
import subprocess
import sys

import joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

# Always work from the folder where app.py lives (needed for online hosting)
os.chdir(os.path.dirname(os.path.abspath(__file__)))

from recommender import SUBJECTS, recommend

st.set_page_config(page_title="Student Performance AI", page_icon="🎓", layout="wide")

# ---------- First-time setup: build data + models automatically if missing ----------
if not (os.path.exists("models/best_model.pkl")
        and os.path.exists("models/kmeans.pkl")
        and os.path.exists("models/meta.json")
        and os.path.exists("data/students_clustered.csv")):
    with st.spinner("First-time setup: building data and models (about 1 minute)..."):
        for script in ["generate_data.py", "preprocess.py", "train_model.py"]:
            subprocess.run([sys.executable, script], check=True)


# ---------- Load model, data ----------
@st.cache_resource
def load_assets():
    model = joblib.load("models/best_model.pkl")
    km = joblib.load("models/kmeans.pkl")
    with open("models/meta.json") as f:
        meta = json.load(f)
    return model, km, meta


@st.cache_data
def load_data():
    return pd.read_csv("data/students_clustered.csv")


try:
    model, km, meta = load_assets()
    df = load_data()
except FileNotFoundError:
    st.error("Model files not found. Run these first: generate_data.py → preprocess.py → train_model.py")
    st.stop()

FEATURES = meta["features"]

st.title("🎓 Student Performance Analysis & Prediction with AI Recommendation Agent")
st.caption("Data Analysis • Machine Learning • Personalized Study Recommendations")

tab1, tab2, tab3 = st.tabs(["🔮 Predict & Recommend", "📊 Data Analysis", "🤖 Model Details"])

# =====================================================================
# TAB 1: Predict + Recommend
# =====================================================================
with tab1:
    st.subheader("Enter student details")
    c1, c2 = st.columns(2)
    with c1:
        name = st.text_input("Student name (optional)", "")
        attendance = st.slider("Attendance (%)", 0, 100, 75)
        study_hours = st.slider("Study hours per day", 0.0, 10.0, 2.5, 0.5)
    with c2:
        marks = {}
        mcols = st.columns(2)
        for i, s in enumerate(SUBJECTS):
            with mcols[i % 2]:
                marks[s] = st.number_input(f"{s.title()} marks", 0, 100, 55, key=s)

    if st.button("Predict & Get Recommendations", type="primary"):
        student = {"attendance": attendance, "study_hours": study_hours, **marks}
        X = pd.DataFrame([student])[FEATURES]
        predicted = float(model.predict(X)[0])
        predicted = max(0.0, min(100.0, predicted))

        # cluster group
        cf = pd.DataFrame([{"attendance": attendance, "study_hours": study_hours,
                            "final_marks": predicted}])[km["features"]]
        group = km["names"][int(km["kmeans"].predict(km["scaler"].transform(cf))[0])]

        rec = recommend(student, predicted, meta["subject_average"])

        st.divider()
        title = f"Results for {name}" if name.strip() else "Results"
        st.subheader(title)

        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted Final Marks", f"{predicted:.1f} / 100")
        m2.metric("Risk Level", rec["risk"])
        m3.metric("Student Group (K-Means)", group)

        left, right = st.columns(2)
        with left:
            st.markdown("#### Subject-wise performance")
            fig, ax = plt.subplots(figsize=(6, 4))
            names = [s.title() for s in SUBJECTS]
            vals = [marks[s] for s in SUBJECTS]
            colors = ["#e74c3c" if v < 50 else "#f1c40f" if v < 65 else "#2ecc71" for v in vals]
            ax.bar(names, vals, color=colors, label="You")
            ax.plot(names, [meta["subject_average"][s] for s in SUBJECTS], "ko--", label="Class average")
            ax.axhline(50, color="red", linestyle=":", linewidth=1)
            ax.set_ylim(0, 100)
            ax.set_ylabel("Marks")
            ax.legend()
            st.pyplot(fig)
        with right:
            st.markdown("#### 🤖 AI Recommendation Agent")
            if rec["weak_subjects"]:
                st.warning("Weak subjects: " + ", ".join(s.title() for s in rec["weak_subjects"]))
            else:
                st.success("No weak subjects. 👏")
            for tip in rec["suggestions"]:
                st.write(tip)

# =====================================================================
# TAB 2: Data analysis
# =====================================================================
with tab2:
    st.subheader("Dataset overview")
    a, b, c, d = st.columns(4)
    a.metric("Students", len(df))
    b.metric("Avg attendance", f"{df['attendance'].mean():.1f}%")
    c.metric("Avg study hours", f"{df['study_hours'].mean():.1f}")
    d.metric("Avg final marks", f"{df['final_marks'].mean():.1f}")

    st.dataframe(df.head(20), width="stretch")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Correlation heatmap**")
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(df[["attendance", "study_hours"] + SUBJECTS + ["final_marks"]].corr(),
                    annot=True, fmt=".2f", cmap="Blues", ax=ax)
        st.pyplot(fig)
    with col2:
        st.markdown("**Subject-wise average marks**")
        fig, ax = plt.subplots(figsize=(6, 5))
        avg = df[SUBJECTS].mean().sort_values()
        sns.barplot(x=avg.index, y=avg.values, hue=avg.index, palette="viridis", legend=False, ax=ax)
        st.pyplot(fig)

    col3, col4 = st.columns(2)
    with col3:
        st.markdown("**Attendance vs Final Marks**")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.regplot(data=df, x="attendance", y="final_marks", scatter_kws={"alpha": 0.4},
                    line_kws={"color": "red"}, ax=ax)
        st.pyplot(fig)
    with col4:
        st.markdown("**Study Hours vs Final Marks**")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.regplot(data=df, x="study_hours", y="final_marks",
                    scatter_kws={"alpha": 0.4, "color": "green"}, line_kws={"color": "red"}, ax=ax)
        st.pyplot(fig)

    st.markdown("**K-Means student groups**")
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.scatterplot(data=df, x="study_hours", y="final_marks", hue="cluster_name", alpha=0.7, ax=ax)
    st.pyplot(fig)

# =====================================================================
# TAB 3: Model details
# =====================================================================
with tab3:
    st.subheader("Model comparison (20% test data)")
    st.dataframe(pd.DataFrame(meta["results"]).T, width="stretch")
    st.success(f"Best model used for prediction: **{meta['best_model']}**")

    st.markdown("**Feature importance (Random Forest)**")
    imp = pd.Series(meta["feature_importance"]).sort_values()
    fig, ax = plt.subplots(figsize=(6, 4))
    imp.plot(kind="barh", color="teal", ax=ax)
    st.pyplot(fig)

    st.markdown("""
**Techniques used**
| Technique | Purpose |
|---|---|
| Linear Regression | Student marks prediction |
| Random Forest Regressor | Performance prediction using multiple student features |
| Correlation Analysis | Find relationship between marks, attendance and study hours |
| K-Means Clustering | Group similar student performance patterns |
| Rule-based | Identify weak subjects and improvement areas |
""")
