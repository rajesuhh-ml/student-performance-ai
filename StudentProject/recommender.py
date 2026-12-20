"""
Step 6: AI PERSONALIZED RECOMMENDATION AGENT (rule-based)
---------------------------------------------------------
Takes the student's data + the model's predicted marks and produces:
  - weak subjects / risk level
  - personalized study suggestions

It is "rule-based" exactly like your notes (Rule-based technique:
identify weak subjects and improvement areas).
"""

SUBJECTS = ["maths", "science", "english", "computer", "social"]

WEAK_LIMIT = 50       # below this = weak subject
AVERAGE_LIMIT = 65    # below this = needs improvement
ATTENDANCE_LIMIT = 75  # college attendance rule


def risk_level(predicted_marks: float) -> str:
    if predicted_marks < 45:
        return "High Risk"
    if predicted_marks < 60:
        return "Medium Risk"
    return "Low Risk"


def recommend(student: dict, predicted_marks: float, class_avg: dict | None = None) -> dict:
    """student = {'attendance':..., 'study_hours':..., 'maths':..., ...}"""
    weak, average, strong = [], [], []
    for s in SUBJECTS:
        m = student[s]
        if m < WEAK_LIMIT:
            weak.append(s)
        elif m < AVERAGE_LIMIT:
            average.append(s)
        else:
            strong.append(s)

    # sort weakest first
    weak.sort(key=lambda s: student[s])

    tips = []

    # ---- subject-based suggestions ----
    for s in weak:
        gap = WEAK_LIMIT - student[s]
        extra = 1.0 if gap > 15 else 0.5
        tips.append(
            f"🔴 {s.title()} is weak ({student[s]:.0f}). Spend about {extra:g} extra hour(s) daily on it, "
            f"revise basics first, then solve previous-year questions."
        )
    for s in average:
        tips.append(
            f"🟡 {s.title()} is average ({student[s]:.0f}). Practise 3-4 problems/questions every day to reach 65+."
        )
    if strong:
        names = ", ".join(x.title() for x in strong)
        tips.append(f"🟢 Good work in {names}. Keep revising weekly so the marks stay high.")

    # ---- attendance ----
    if student["attendance"] < ATTENDANCE_LIMIT:
        tips.append(
            f"📅 Attendance is {student['attendance']:.0f}% (below {ATTENDANCE_LIMIT}%). "
            f"Attend all classes from now; you may face exam eligibility problems."
        )
    elif student["attendance"] < 85:
        tips.append("📅 Attendance is okay, but aim for 85%+ — regular classes improve marks.")

    # ---- study hours ----
    sh = student["study_hours"]
    if sh < 2:
        tips.append(f"⏰ You study only {sh:g} hr/day. Increase to at least 3 hours with a fixed daily timetable.")
    elif sh < 3:
        tips.append(f"⏰ You study {sh:g} hr/day. Try 3-4 hours with short breaks (Pomodoro: 25 min study + 5 min break).")
    else:
        tips.append(f"⏰ {sh:g} hr/day study time is good. Focus on quality: practise tests, not just reading.")

    # ---- predicted vs current ----
    current_avg = sum(student[s] for s in SUBJECTS) / len(SUBJECTS)
    if predicted_marks < current_avg - 5:
        tips.append("📉 Predicted marks are lower than your internal average. Revise more before the final exam.")
    elif predicted_marks > current_avg + 5:
        tips.append("📈 Predicted marks are higher than your internal average. Your habits are helping, keep going.")

    # ---- compare with class average ----
    if class_avg:
        below = [s for s in SUBJECTS if student[s] < class_avg.get(s, 0) - 5]
        if below:
            tips.append("📊 Below class average in: " + ", ".join(s.title() for s in below) + ".")

    return {
        "risk": risk_level(predicted_marks),
        "weak_subjects": weak,
        "average_subjects": average,
        "strong_subjects": strong,
        "suggestions": tips,
    }


if __name__ == "__main__":
    demo = {"attendance": 68, "study_hours": 1.5, "maths": 38, "science": 55,
            "english": 62, "computer": 70, "social": 48}
    out = recommend(demo, predicted_marks=47.0)
    print("Risk:", out["risk"])
    print("Weak:", out["weak_subjects"])
    for t in out["suggestions"]:
        print("-", t)
