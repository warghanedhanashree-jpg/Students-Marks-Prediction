import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Page configuration: dashboard setting
st.set_page_config(
    page_title="Student Performance AI",
    page_icon="🎓",
    layout="wide"
)

# Load trained model
@st.cache_resource
def load_model():
    model_path = Path(__file__).parent / "student_performance_model_v2.pkl"
    return joblib.load(model_path)

model = load_model()

# Dashboard heading
st.title("Student Performance Analytics")
st.subheader("AI-Based Student Performance Prediction")

st.write(
    "Analyze student information and estimate academic performance "
    "using a trained Machine Learning Model."
)

st.info(
    "Educational demonstration project using a synthetic dataset. "
    "Predictions are estimates, not guaranteed academic outcomes."
)

st.divider()

# Student input form
st.header("Enter Student Information")
with st.form("student_prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        attendance = st.number_input(
            "Attendance (%)", 0, 100, 85
        )
        study_hours = st.number_input(
            "Study Hours per Day", 0, 24, 4
        )
        previous_marks = st.number_input(
            "Previous Marks", 0, 100, 70
        )
        assignment_score = st.number_input(
            "Assignment Score", 0, 100, 80
        )
        sleep_hours = st.number_input(
            "Sleep Hours", 0, 24, 7
        )

    with col2:
        revision_hours = st.number_input(
            "Revision Hours", 0, 24, 2
        )
        participation = st.number_input(
            "Class Participation (1-10)", 1, 10, 8
        )
        internet_access = st.selectbox(
            "Internet Access", ["Yes", "No"]
        )
        extracurricular = st.selectbox(
            "Extracurricular Activities", ["Yes", "No"]
        )
        stress_level = st.selectbox(
            "Stress Level", ["Low", "Medium", "High"]
        )

    submitted = st.form_submit_button("Predict Performance")

# Prediction evaluation outside or inside submitted scope
if submitted:
    new_student = pd.DataFrame([{
        "Attendance": attendance,
        "Study_Hours": study_hours,
        "Previous_Marks": previous_marks,
        "Assignment_Score": assignment_score,
        "Sleep_Hours": sleep_hours,
        "Revision_Hours": revision_hours,
        "Class_Participation": participation,
        "Internet_Access": internet_access,
        "Extracurricular": extracurricular,
        "Stress_Level": stress_level
    }])

    prediction = float(model.predict(new_student)[0])
    st.divider()
    st.header("Prediction Results")
    st.metric(
        "Estimated Final Marks",
        f"{prediction:.2f}"
    )

    # Illustrative rule-based category
    if prediction >= 85:
        category = "Excellent"
    elif prediction >= 70:
        category = "Good"
    elif prediction >= 50:
        category = "Average"
    else:
        category = "Needs Improvement"

    st.success(f"Illustrative Performance Category: {category}")

    st.caption(
        "This category is based on example thresholds, "
        "not a separate trained classification model."
    )

    # Rule-based recommendations
    suggestions = []

    if attendance < 75:
        suggestions.append("Improve attendance.")

    if study_hours < 2:
        suggestions.append("Increase daily study time.")

    if revision_hours < 1:
        suggestions.append("Practice regular revision.")

    if stress_level == "High":
        suggestions.append("Consider appropriate stress support.")

    if sleep_hours < 6:
        suggestions.append("Improve sleep routine.")

    st.subheader("Student Recommendations")

    if suggestions:
        for suggestion in suggestions:
            st.warning(suggestion)
    else:
        st.success("Maintain your current study routine.")

    # Input summary
    st.subheader("Student Information Summary")
    st.dataframe(new_student, use_container_width=True)

    # Download report
    report = new_student.copy()
    report["Predicted_Final_Marks"] = prediction
    report["Illustrative_Category"] = category
    report["Suggestions"] = ", ".join(suggestions)

    st.download_button(
        label="Download Student Report",
        data=report.to_csv(index=False),
        file_name="student_prediction_report.csv",
        mime="text/csv"
    )

st.divider()
st.caption(
    "Student Performance Analytics - Machine Learning Project"
)
