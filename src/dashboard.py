
import streamlit as st

import pandas as pd

import os



st.set_page_config(page_title="Patient Readmission Risk Dashboard", layout="wide")



st.title("Patient Readmission Risk Dashboard")

st.caption("GenAI-powered clinical risk summaries for care management teams")



tab1, tab2 = st.tabs(["Patient Risk Explorer", "Data Insights (EDA)"])



with tab1:

    df = pd.read_csv("../outputs/patient_summaries_with_ai.csv")



    st.sidebar.header("Filters")

    age_filter = st.sidebar.multiselect("Age Group", options=df["age_group"].unique(), default=df["age_group"].unique())

    gender_filter = st.sidebar.multiselect("Gender", options=df["gender"].unique(), default=df["gender"].unique())

    risk_threshold = st.sidebar.slider("Minimum Risk Score", 0.0, 1.0, 0.5, 0.01)



    filtered = df[

        (df["age_group"].isin(age_filter)) &

        (df["gender"].isin(gender_filter)) &

        (df["risk_score"] >= risk_threshold)

    ].sort_values("risk_score", ascending=False)



    col1, col2, col3 = st.columns(3)

    col1.metric("Patients Shown", len(filtered))

    col2.metric("Avg Risk Score", f"{filtered['risk_score'].mean():.2f}" if len(filtered) else "-")

    col3.metric("Highest Risk", f"{filtered['risk_score'].max():.2f}" if len(filtered) else "-")



    st.divider()



    for _, row in filtered.iterrows():

        with st.container(border=True):

            c1, c2 = st.columns([1, 3])

            with c1:

                st.metric("Risk Score", f"{row['risk_score']:.0%}")

                st.write(f"**Age:** {row['age_group']}")

                st.write(f"**Gender:** {row['gender']}")

            with c2:

                st.write("**AI-Generated Clinical Summary:**")

                col_name = "ai_insight_clean" if "ai_insight_clean" in row else "ai_insight"

                st.info(row[col_name])



with tab2:

    st.subheader("Exploratory Data Analysis")

    st.write("Key patterns found in 101,766 hospital encounters that informed model design.")



    chart_files = {

        "readmission_by_age.png": "30-Day Readmission Rate by Age Group",

        "readmission_by_prior_visits.png": "Readmission Rate by Prior Inpatient Visits",

        "readmission_by_los.png": "Readmission Rate by Length of Stay",

        "correlation_heatmap.png": "Correlation Heatmap - Numeric Features",

        "confusion_matrix.png": "Confusion Matrix - XGBoost Model",

        "roc_curve.png": "ROC Curve - XGBoost Model (AUC 0.68)",

        "feature_importance.png": "Top 15 Feature Importances"

    }



    cols = st.columns(2)

    i = 0

    for filename, caption in chart_files.items():

        path = os.path.join("..", "outputs", filename)

        if os.path.exists(path):

            with cols[i % 2]:

                st.image(path, caption=caption, use_container_width=True)

            i += 1

        else:

            st.warning(f"Missing: {filename}")

