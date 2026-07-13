

import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Employee Attrition Predictor", page_icon="🧑‍💼", layout="centered")


@st.cache_resource
def load_model(path: str = "model.pkl"):
    return joblib.load(path)


def scale_value(raw_value: float, col: str, scaling_stats: dict) -> float:
    stats = scaling_stats[col]
    return (raw_value - stats["mean"]) / stats["std"]


def numeric_input(label, col, numeric_stats, key=None, integer=True):
    stats = numeric_stats[col]
    lo, hi, default = stats["min"], stats["max"], stats["mean"]
    if integer:
        return st.number_input(
            label, min_value=int(lo), max_value=int(hi) if hi > lo else int(lo) + 1,
            value=int(round(default)), step=1, key=key or col,
        )
    return st.number_input(
        label, min_value=float(lo), max_value=float(hi) if hi > lo else float(lo) + 1,
        value=float(default), step=1.0, key=key or col,
    )


def main():
    st.title("🧑‍💼 Employee Attrition Predictor")
    st.write(
        "Fill in the employee details below and click **Predict** to estimate "
        "the likelihood that this employee will leave the company."
    )

    try:
        data = load_model()
    except FileNotFoundError:
        st.error(
            "Could not find 'model.pkl'. Please run `python train_model.py` "
            "first (with 'HR-Employee-Attrition.csv' in the same folder) to "
            "generate the trained model file."
        )
        return

    model = data["model"]
    scaling_stats = data["scaling_stats"]
    numeric_stats = data["numeric_stats"]
    categorical_options = data["categorical_options"]
    feature_columns = data["feature_columns"]
    numeric_columns = data["numeric_columns"]
    categorical_columns = data["categorical_columns"]
    accuracy = data.get("accuracy")

    
    constant_numeric = {c: numeric_stats[c]["mean"] for c in numeric_columns if numeric_stats[c]["min"] == numeric_stats[c]["max"]}
    constant_categorical = {c: categorical_options[c][0] for c in categorical_columns if len(categorical_options[c]) == 1}

    variable_numeric = [c for c in numeric_columns if c not in constant_numeric]
    variable_categorical = [c for c in categorical_columns if c not in constant_categorical]

    responses = {}

    tab1, tab2, tab3, tab4 = st.tabs(["👤 Personal", "💼 Job", "💰 Compensation", "📊 Satisfaction"])

    personal_fields = ["Age", "Gender", "MaritalStatus", "DistanceFromHome", "Education", "EducationField"]
    job_fields = ["Department", "JobRole", "BusinessTravel", "OverTime", "NumCompaniesWorked",
                  "YearsAtCompany", "YearsSinceLastPromotion", "TrainingTimesLastYear", "EmployeeNumber"]
    comp_fields = ["DailyRate", "HourlyRate", "MonthlyIncome", "MonthlyRate", "PercentSalaryHike", "StockOptionLevel"]
    satisfaction_fields = ["EnvironmentSatisfaction", "JobInvolvement", "JobSatisfaction",
                            "RelationshipSatisfaction", "WorkLifeBalance"]

    def render_field(col, container):
        if col in variable_categorical:
            responses[col] = container.selectbox(col, options=categorical_options[col], key=col)
        elif col in variable_numeric:
            responses[col] = numeric_input(col, col, numeric_stats, key=col)

    with tab1:
        for col in personal_fields:
            render_field(col, st)

    with tab2:
        for col in job_fields:
            render_field(col, st)

    with tab3:
        for col in comp_fields:
            render_field(col, st)

    with tab4:
        st.caption("Rate each on a scale from 1 (Low) to 4 (High), unless noted otherwise.")
        for col in satisfaction_fields:
            render_field(col, st)

    
    placed = set(personal_fields + job_fields + comp_fields + satisfaction_fields)
    leftover = [c for c in (variable_numeric + variable_categorical) if c not in placed]
    if leftover:
        with st.expander("Additional fields"):
            for col in leftover:
                render_field(col, st)

    st.divider()

    if st.button("Predict", type="primary"):
        row = {}
        for col in feature_columns:
            if col in constant_numeric:
                row[col] = constant_numeric[col]
            elif col in constant_categorical:
                row[col] = constant_categorical[col]
            elif col in numeric_columns:
                row[col] = scale_value(responses[col], col, scaling_stats)
            else:
                row[col] = responses[col]

        input_df = pd.DataFrame([row])[feature_columns]

        prediction = model.predict(input_df)[0]
        proba = model.predict_proba(input_df)[0][1]  
        if prediction == 1:
            st.error(f"⚠️ This employee is **likely to leave**. (Estimated probability: {proba:.1%})")
        else:
            st.success(f"✅ This employee is **likely to stay**. (Estimated probability of leaving: {proba:.1%})")

        st.progress(min(max(proba, 0.0), 1.0))

    st.divider()
    with st.expander("ℹ️ About this model"):
        st.write(
            f"""
            - **Model type:** Logistic Regression (with One-Hot Encoding for categorical features)
            - **Target:** Attrition (Yes/No — will the employee leave the company)
            - **Preprocessing:** numeric features were standardized (mean 0, std 1);
              highly-correlated columns (JobLevel, PerformanceRating, YearsWithCurrManager,
              YearsInCurrentRole, TotalWorkingYears) were dropped before training.
            {f"- **Test accuracy:** {accuracy:.1%}" if accuracy is not None else ""}
            """
        )


if __name__ == "__main__":
    main()
