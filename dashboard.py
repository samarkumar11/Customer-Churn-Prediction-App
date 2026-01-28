import streamlit as st
import pandas as pd
import joblib
# Page config
st.set_page_config(page_title="Customer Churn Predictor", layout="wide")

# Load assets
@st.cache_resource
def load_assets():
    model = joblib.load("churn_model.pkl")
    scaler = joblib.load("scaler.pkl")
    kmeans = joblib.load("kmeans.pkl")
    feat_cols = joblib.load("feature_columns.pkl")

    df_orig = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
    df_orig["TotalCharges"] = pd.to_numeric(df_orig["TotalCharges"], errors="coerce")

    median_monthly = df_orig["MonthlyCharges"].median()
    median_clv = (df_orig["MonthlyCharges"] * df_orig["tenure"]).median()

    return model, scaler, kmeans, feat_cols, median_monthly, median_clv


try:
    model, scaler, kmeans, feat_cols, MEDIAN_MONTHLY, MEDIAN_CLV = load_assets()
except:
    st.error("Error loading models or files.")
    st.stop()


st.title("📊 Customer Churn Prediction Dashboard")

# Sidebar Inputs
with st.sidebar:
    st.header("Customer Details")

    gender = st.selectbox("Gender", ["Male", "Female"])
    senior = st.checkbox("Senior Citizen")
    partner = st.selectbox("Partner", ["Yes", "No"])
    dependents = st.selectbox("Dependents", ["Yes", "No"])

    tenure = st.slider("Tenure (Months)", 0, 72, 12)
    phone_service = st.selectbox("Phone Service", ["Yes", "No"])
    multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
    internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])

    online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
    online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
    device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
    tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
    streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
    streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])

    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
    payment_method = st.selectbox(
        "Payment Method",
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
    )

    monthly_charges = st.number_input("Monthly Charges ($)", 0.0, 1000.0, 50.0)
    total_charges = st.number_input("Total Charges ($)", 0.0, 10000.0, 500.0)


def predict():
    data = {
        "gender": gender,
        "SeniorCitizen": int(senior),
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges
    }

    df = pd.DataFrame([data])

    # Feature engineering
    service_cols = [
        "PhoneService", "OnlineSecurity", "OnlineBackup",
        "DeviceProtection", "TechSupport",
        "StreamingTV", "StreamingMovies"
    ]

    df["num_services"] = (df[service_cols] == "Yes").sum(axis=1)
    df["is_monthly_contract"] = (df["Contract"] == "Month-to-month").astype(int)
    df["high_value_customer"] = (df["MonthlyCharges"] > MEDIAN_MONTHLY).astype(int)
    df["CLV"] = df["MonthlyCharges"] * df["tenure"]

    # Binary encoding
    binary_cols = [
        "Partner", "Dependents", "PhoneService",
        "OnlineSecurity", "OnlineBackup",
        "DeviceProtection", "TechSupport",
        "StreamingTV", "StreamingMovies",
        "PaperlessBilling"
    ]

    for col in binary_cols:
        df[col] = (df[col] == "Yes").astype(int)

    # One-hot encoding
    df = pd.get_dummies(
        df,
        columns=["Contract", "PaymentMethod", "InternetService", "MultipleLines"],
        drop_first=True
    )

    # Drop unused
    df = df.drop(columns=["gender", "TotalCharges", "MonthlyCharges"], errors="ignore")

    # Align scaler columns
    scaler_cols = [c for c in feat_cols if c != "segment"]
    for col in scaler_cols:
        if col not in df.columns:
            df[col] = 0

    df = df[scaler_cols]

    # Scale + segment
    X_scaled = scaler.transform(df)
    df["segment"] = kmeans.predict(X_scaled)

    # Final prediction
    df_final = df[feat_cols]
    prob = model.predict_proba(df_final)[0][1]

    return prob, df["CLV"].values[0]


if st.button("Predict Churn Risk"):
    prob, clv = predict()

    st.divider()
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Churn Probability")
        st.metric("Probability", f"{prob:.1%}")

        if prob > 0.6:
            st.error("High Risk of Churn")
        elif prob > 0.4:
            st.warning("Moderate Risk")
        else:
            st.success("Low Risk")

    with col2:
        st.subheader("Customer Value")
        st.metric("CLV", f"${clv:,.2f}")

        if prob > 0.6 and clv > MEDIAN_CLV:
            risk_group = "High Value - At Risk"
        elif prob > 0.6:
            risk_group = "Low Value - At Risk"
        else:
            risk_group = "Low Risk"

        st.info(f"Segment: **{risk_group}**")

    st.progress(float(prob))
