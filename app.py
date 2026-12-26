import streamlit as st
import pandas as pd
import pickle
import os

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="Loan Approval Prediction & Eligibility Assessment",
    page_icon="🏦",
    layout="wide"
)

# --------------------------------
# MAIN TITLE
# --------------------------------

st.title("🏦 Loan Approval Prediction and Eligibility Assessment System")

st.write(
    "An intelligent loan assessment application featuring "
    "Machine Learning-based loan approval prediction and "
    "maximum loan eligibility calculation."
)

st.divider()

# --------------------------------
# LOAD MACHINE LEARNING MODEL
# --------------------------------

MODEL_PATH = os.path.join(
    os.path.dirname(__file__),
    "loan_status_model.pkl"
)

try:
    with open(MODEL_PATH, "rb") as file:
        model_bundle = pickle.load(file)

    model = model_bundle["model"]
    features = model_bundle["features"]

except FileNotFoundError:
    st.error("Model file not found. Keep loan_status_model.pkl in the same folder as app.py.")
    st.stop()

except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()


# --------------------------------
# MODEL PERFORMANCE
# --------------------------------

st.subheader("📊 Machine Learning Model Performance")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Accuracy", "79.03%")
col2.metric("Precision", "80.00%")
col3.metric("Recall", "93.02%")
col4.metric("F1 Score", "86.02%")

st.caption(
    "Performance metrics from the evaluated Logistic Regression model."
)

st.divider()


# --------------------------------
# APPLICANT INFORMATION
# --------------------------------

st.subheader("👤 Applicant Information")

col1, col2 = st.columns(2)

with col1:

    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    married = st.selectbox(
        "Marital Status",
        ["Yes", "No"]
    )

    dependents = st.selectbox(
        "Number of Dependents",
        ["0", "1", "2", "3+"]
    )

    education = st.selectbox(
        "Education",
        ["Graduate", "Not Graduate"]
    )

with col2:

    self_employed = st.selectbox(
        "Self Employed",
        ["No", "Yes"]
    )

    property_area = st.selectbox(
        "Property Area",
        ["Urban", "Semiurban", "Rural"]
    )

    credit_history = st.selectbox(
        "Credit History",
        ["Good", "Bad"]
    )


# --------------------------------
# FINANCIAL INFORMATION
# --------------------------------

st.subheader("💰 Financial Information")

col3, col4 = st.columns(2)

with col3:

    annual_income = st.number_input(
        "Applicant Annual Income (₹)",
        min_value=0,
        value=1000000,
        step=50000
    )

    coapplicant_income = st.number_input(
        "Co-applicant Monthly Income (₹)",
        min_value=0,
        value=0,
        step=5000
    )

with col4:

    loan_amount = st.number_input(
        "Requested Loan Amount (₹)",
        min_value=0,
        value=120000,
        step=10000
    )

    loan_term = st.selectbox(
        "Loan Term (Months)",
        [12, 36, 60, 120, 180, 240, 300, 360, 480],
        index=7
    )


# --------------------------------
# INPUT CONVERSION
# --------------------------------

# Convert annual income into monthly income.
applicant_monthly_income = annual_income / 12

# Dataset LoanAmount is represented in thousands.
# Convert rupees into thousands for model input.
loan_amount_model = loan_amount / 1000


# --------------------------------
# CATEGORICAL ENCODING
# --------------------------------

gender_value = 1 if gender == "Male" else 0

married_value = 1 if married == "Yes" else 0

dependents_value = (
    3 if dependents == "3+" else int(dependents)
)

education_value = 1 if education == "Graduate" else 0

self_employed_value = 1 if self_employed == "Yes" else 0

credit_history_value = 1 if credit_history == "Good" else 0

property_area_value = {
    "Rural": 0,
    "Semiurban": 1,
    "Urban": 2
}[property_area]


# --------------------------------
# LOAN STATUS PREDICTION
# --------------------------------

st.divider()

st.subheader("🔍 Loan Approval Prediction")

if st.button("Predict Loan Status", use_container_width=True):

    if annual_income <= 0:
        st.warning("Please enter a valid annual income.")

    elif loan_amount <= 0:
        st.warning("Please enter a valid loan amount.")

    else:

        input_data = {
            "Gender": gender_value,
            "Married": married_value,
            "Dependents": dependents_value,
            "Education": education_value,
            "Self_Employed": self_employed_value,
            "ApplicantIncome": applicant_monthly_income,
            "CoapplicantIncome": coapplicant_income,
            "LoanAmount": loan_amount_model,
            "Loan_Amount_Term": loan_term,
            "Credit_History": credit_history_value,
            "Property_Area": property_area_value
        }

        input_df = pd.DataFrame([input_data])

        # Maintain training feature order.
        input_df = input_df[features]

        prediction = model.predict(input_df)

        st.divider()

        if prediction[0] == 1:

            st.success("🎉 LOAN APPROVED")

            st.write(
                "The Machine Learning model predicts "
                "that this loan application is likely to be approved."
            )

        else:

            st.error("❌ LOAN REJECTED")

            st.write(
                "The Machine Learning model predicts "
                "that this loan application is likely to be rejected."
            )

        # Display prediction probabilities if available.
        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(input_df)[0]

            st.subheader("Prediction Probability")

            col5, col6 = st.columns(2)

            col5.metric(
                "Rejection Probability",
                f"{probabilities[0] * 100:.2f}%"
            )

            col6.metric(
                "Approval Probability",
                f"{probabilities[1] * 100:.2f}%"
            )


# --------------------------------
# MAXIMUM LOAN ELIGIBILITY
# --------------------------------

st.divider()

st.subheader("💵 Maximum Loan Eligibility Calculator")

st.write(
    "Estimate the maximum loan amount based on monthly salary, "
    "existing EMI, interest rate and repayment period."
)

col7, col8 = st.columns(2)

with col7:

    monthly_salary = st.number_input(
        "Monthly Salary (₹)",
        min_value=0,
        value=80000,
        step=5000,
        key="monthly_salary"
    )

    existing_emi = st.number_input(
        "Existing Monthly EMI (₹)",
        min_value=0,
        value=0,
        step=1000
    )

with col8:

    interest_rate = st.number_input(
        "Annual Interest Rate (%)",
        min_value=0.1,
        max_value=30.0,
        value=9.0,
        step=0.5
    )

    repayment_years = st.selectbox(
        "Repayment Period (Years)",
        [5, 10, 15, 20, 25, 30],
        index=3
    )


if st.button(
    "Calculate Maximum Loan Amount",
    use_container_width=True
):

    # Illustrative assumption:
    # Maximum 50% of monthly income can be used for total EMI.

    maximum_emi = (monthly_salary * 0.50) - existing_emi

    if maximum_emi <= 0:

        st.warning(
            "Your existing EMI is too high for this eligibility calculation."
        )

    else:

        monthly_rate = interest_rate / (12 * 100)

        total_months = repayment_years * 12

        loan_eligibility = maximum_emi * (
            (1 + monthly_rate) ** total_months - 1
        ) / (
            monthly_rate * (1 + monthly_rate) ** total_months
        )

        st.success(
            f"Estimated Maximum Loan Amount: ₹{loan_eligibility:,.2f}"
        )

        st.info(
            f"Estimated Maximum Monthly EMI: ₹{maximum_emi:,.2f}"
        )

        st.caption(
            "This is an illustrative estimate based on a 50% EMI-to-income "
            "assumption, not an actual bank eligibility decision."
        )


# --------------------------------
# SIDEBAR
# --------------------------------

st.sidebar.title("🏦 Loan Assessment System")

st.sidebar.write(
    "Loan Approval Prediction and Eligibility Assessment"
)

st.sidebar.divider()

st.sidebar.subheader("Project Modules")

st.sidebar.write("1. Applicant Information")
st.sidebar.write("2. Loan Status Prediction")
st.sidebar.write("3. Maximum Loan Eligibility")
st.sidebar.write("4. Prediction Probability")

st.sidebar.divider()

st.sidebar.subheader("Machine Learning Algorithms")

st.sidebar.write("1. Logistic Regression")
st.sidebar.write("2. Decision Tree")
st.sidebar.write("3. Random Forest")

st.sidebar.divider()

st.sidebar.subheader("Technologies Used")

st.sidebar.write("Python")
st.sidebar.write("Pandas")
st.sidebar.write("NumPy")
st.sidebar.write("Scikit-learn")
st.sidebar.write("Streamlit")

st.sidebar.divider()

st.sidebar.caption(
    "Academic Machine Learning Project"
)