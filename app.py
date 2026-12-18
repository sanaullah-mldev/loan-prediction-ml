import os  # Handle cross-platform paths for saved model artifacts
import joblib  # Load persisted scikit-learn model and scaler
import numpy as np  # Build numeric feature arrays for inference
import streamlit as st  # Render interactive web application UI

st.set_page_config(page_title="Loan Approval Predictor", page_icon="🏦", layout="centered")

BASE_DIR = os.path.dirname(__file__)
MODEL_PATH = os.path.join(BASE_DIR, "loan_rf_model.joblib")
SCALER_PATH = os.path.join(BASE_DIR, "loan_scaler.joblib")


@st.cache_resource
def load_artifacts():
    # Cache model and scaler across Streamlit reruns
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler


st.title("Loan Approval Predictor")
st.write("Enter applicant details to estimate loan approval status.")

try:
    model, scaler = load_artifacts()
except Exception as exc:
    st.error(f"Could not load model artifacts: {exc}")
    st.stop()

dependents = st.selectbox("Dependents", options=[0, 1, 2, 3], index=0)
applicant_income = st.number_input("Applicant Income", min_value=0.0, value=5000.0, step=100.0)
coapplicant_income = st.number_input("Coapplicant Income", min_value=0.0, value=0.0, step=100.0)
loan_amount = st.number_input("Loan Amount (in thousands)", min_value=1.0, value=128.0, step=1.0)
loan_amount_term = st.number_input("Loan Amount Term (months)", min_value=12.0, value=360.0, step=12.0)
credit_history = st.selectbox("Credit History", options=[1.0, 0.0], index=0)

gender_male = 1 if st.selectbox("Gender", ["Male", "Female"]) == "Male" else 0
married_yes = 1 if st.selectbox("Married", ["Yes", "No"]) == "Yes" else 0
education_not_grad = 1 if st.selectbox("Education", ["Graduate", "Not Graduate"]) == "Not Graduate" else 0
self_employed_yes = 1 if st.selectbox("Self Employed", ["No", "Yes"]) == "Yes" else 0

property_area = st.selectbox("Property Area", ["Semiurban", "Urban", "Rural"])
property_semiurban = 1 if property_area == "Semiurban" else 0
property_urban = 1 if property_area == "Urban" else 0

# Exact column order matching X_train.columns (12 features)
features = np.array([[
    dependents,
    applicant_income,
    coapplicant_income,
    loan_amount,
    loan_amount_term,
    credit_history,
    gender_male,
    married_yes,
    education_not_grad,
    self_employed_yes,
    property_semiurban,
    property_urban,
]], dtype=float)

if st.button("Predict Loan Status"):
    if features.shape[1] != scaler.n_features_in_:
        st.error(
            f"Feature count mismatch: got {features.shape[1]}, expected {scaler.n_features_in_}."
        )
    else:
        # Scale input features before running model prediction
        scaled_features = scaler.transform(features)
        raw_prediction = model.predict(scaled_features)[0]
        probabilities = model.predict_proba(scaled_features)[0]

        # Align probability lookup with trained model class labels
        classes_list = [str(c).strip().upper() for c in model.classes_]
        if "Y" in classes_list:
            approved_idx = classes_list.index("Y")
        elif "1" in classes_list:
            approved_idx = classes_list.index("1")
        else:
            approved_idx = len(probabilities) - 1

        probability = float(probabilities[approved_idx])
        is_approved = str(raw_prediction).strip().upper() in {"1", "Y", "YES", "APPROVED"}

        if is_approved:
            st.success(f"Loan Approved (Probability: {probability:.2%})")
        else:
            st.warning(f"Loan Rejected (Approval Probability: {probability:.2%})")
