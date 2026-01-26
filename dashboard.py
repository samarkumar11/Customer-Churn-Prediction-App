import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Page config
st.set_page_config(page_title="Customer Churn Predictor", layout="wide")

# Load assets
@st.cache_resource
def load_assets():
    model = joblib.load("churn_model.pkl")
    scaler = joblib.load("scaler.pkl")
    kmeans = joblib.load("kmeans.pkl")
    features = joblib.load("feature_columns.pkl")
    
    # Load original data to get medians for feature engineering
    # In a production app, these stats should be saved in a config/metadata file
    df_orig = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')
    df_orig['TotalCharges'] = pd.to_numeric(df_orig['TotalCharges'], errors='coerce')
    median_monthly = df_orig['MonthlyCharges'].median()
    median_clv = (df_orig['MonthlyCharges'] * df_orig['tenure']).median()
    
    return model, scaler, kmeans, features, median_monthly, median_clv

try:
    model, scaler, kmeans, feat_cols, MEDIAN_MONTHLY, MEDIAN_CLV = load_assets()
except Exception as e:
    st.error(f"Error loading assets. Please run app.py first to generate models. Error: {e}")
    st.stop()

st.title("📊 Customer Churn Prediction Dashboard")

# Input Form
with st.sidebar:
    st.header("Customer Details")
    
    # Demographics
    gender = st.selectbox("Gender", ["Male", "Female"])
    senior = st.checkbox("Senior Citizen")
    partner = st.selectbox("Partner", ["Yes", "No"])
    dependents = st.selectbox("Dependents", ["Yes", "No"])
    
    # Services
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
    
    # Billing
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
    payment_method = st.selectbox("Payment Method", [
        "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
    ])
    monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, value=50.0)
    total_charges = st.number_input("Total Charges ($)", min_value=0.0, value=500.0)

# Main Logic
def predict():
    # 1. Prepare raw dataframe
    data = {
        'gender': gender,
        'SeniorCitizen': 1 if senior else 0,
        'Partner': partner,
        'Dependents': dependents,
        'tenure': tenure,
        'PhoneService': phone_service,
        'MultipleLines': multiple_lines,
        'InternetService': internet_service,
        'OnlineSecurity': online_security,
        'OnlineBackup': online_backup,
        'DeviceProtection': device_protection,
        'TechSupport': tech_support,
        'StreamingTV': streaming_tv,
        'StreamingMovies': streaming_movies,
        'Contract': contract,
        'PaperlessBilling': paperless,
        'PaymentMethod': payment_method,
        'MonthlyCharges': monthly_charges,
        'TotalCharges': total_charges
    }
    df = pd.DataFrame([data])
    
    # 2. Feature Engineering (Must match app.py)
    service_cols = [
        'PhoneService','OnlineSecurity','OnlineBackup',
        'DeviceProtection','TechSupport',
        'StreamingTV','StreamingMovies'
    ]
    df['num_services'] = (df[service_cols] == 'Yes').sum(axis=1)
    df['is_monthly_contract'] = (df['Contract'] == 'Month-to-month').astype(int)
    df['high_value_customer'] = (df['MonthlyCharges'] > MEDIAN_MONTHLY).astype(int)
    df['CLV'] = df['MonthlyCharges'] * df['tenure']
    
    # 3. Preprocessing for Clustering (segment)
    # Need to process df to look like X usually does for clustering
    # Dropping columns not used or drop in app.py
    # app.py drops 'customerID' (we don't have it), 'TotalCharges' (line 64), 'Churn' (we don't have it)
    # 'gender' (line 81)
    # 'MonthlyCharges' (line 79) -> Wait, line 79 drops MonthlyCharges from X!
    
    # Let's verify X structure in app.py before scaling
    # X excludes: customerID, Churn, TotalCharges, gender, MonthlyCharges
    # X includes: SeniorCitizen, tenure, num_services, is_monthly_contract, high_value_customer, CLV
    # And the encoded categorical columns.
    
    df_proc = df.copy()
    
    # Encode Binary
    binary_cols = [
        'Partner','Dependents','PhoneService',
        'OnlineSecurity','OnlineBackup',
        'DeviceProtection','TechSupport',
        'StreamingTV','StreamingMovies',
        'PaperlessBilling'
    ] # Note: app.py lists these
    
    for col in binary_cols:
        df_proc[col] = (df_proc[col] == 'Yes').astype(int)
        
    # Dummy Encode Multi-cat
    multi_cat_cols = ['Contract','PaymentMethod','InternetService','MultipleLines']
    df_proc = pd.get_dummies(df_proc, columns=multi_cat_cols, drop_first=True)
    
    # Drop unused for model (aligning with app.py logic)
    cols_to_drop = ['gender', 'TotalCharges', 'MonthlyCharges'] 
    # Note: app.py drops TotalCharges line 64, gender line 81, MonthlyCharges line 79.
    df_proc = df_proc.drop(columns=[c for c in cols_to_drop if c in df_proc.columns])
    
    # Align columns
    # We must ensure all columns from training are present
    # Get numeric cols for scaling (from app.py logic)
    # X_scaled = scaler.fit_transform(X)
    # We need to ensure df_proc has the same columns as X passed to scaler logic?
    # Wait, app.py logic:
    # X is fully encoded (binary + dummies) BEFORE scaling.
    # So we need to align df_proc to match the columns X had before scaling.
    # The 'feature_columns.pkl' saves X_model.columns, which is AFTER segment is added.
    # But scaling happens BEFORE segment is added.
    # The scaler was fitted on 'X', which was before adding 'segment'.
    
    # We need to know the columns expected by the scaler.
    # Since we didn't save the scaler feature names explicitly, we have to assume the get_dummies 
    # and drop logic produces the exact same set of columns if we align with a reference.
    # Use 'feature_columns.pkl' (which includes 'segment') to reconstruct the pre-segment existing columns?
    # X_model columns = X columns + ['segment'].
    # So scaler columns = [c for c in feat_cols if c != 'segment']
    
    scaler_cols = [c for c in feat_cols if c != 'segment']
    
    # Add missing cols with 0
    for col in scaler_cols:
        if col not in df_proc.columns:
            df_proc[col] = 0
            
    # Reorder
    df_proc = df_proc[scaler_cols]
    
    # Scale
    try:
        X_scaled = scaler.transform(df_proc)
    except Exception as e:
        st.error(f"Scaling error: {e}")
        return
        
    # Predict Segment
    segment = kmeans.predict(X_scaled)
    df_proc['segment'] = segment
    
    # Final Model Prediction
    # Model expects X_model columns (which is X_scaled_features?? No, app.py:
    # X_model = X.copy()
    # X_model['segment'] = ...
    # X_train, ... = train_test_split(X_model...)
    # log_model.fit(X_train...)
    #
    # Wait, app.py lines 112-113: X_scaled = scaler.fit_transform(X)
    # Then KMeans uses X_scaled.
    # Then df['segment'] = ...
    # Then X_model = X.copy() (The UN-SCALED X with dummies) + 'segment'.
    # Then XGBoost fits on X_model.
    #
    # SO: XGBoost expects UN-SCALED features + segment.
    
    # We have df_proc which is un-scaled (just encoded).
    # We added segment.
    # Reorder to match model columns
    df_final = df_proc[feat_cols]
    
    # Predict
    prob = model.predict_proba(df_final)[:, 1][0]
    return prob, df['CLV'].values[0]

if st.button("Predict Churn Risk"):
    prob, clv = predict()
    
    st.divider()
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Churn Probability")
        st.metric(label="Probability", value=f"{prob:.1%}")
        
        if prob > 0.6:
            st.error("High Risk of Churn")
        elif prob > 0.4:
            st.warning("Moderate Risk")
        else:
            st.success("Low Risk")
            
    with col2:
        st.subheader("Customer Value Analysis")
        st.metric(label="Customer Lifetime Value (CLV)", value=f"${clv:,.2f}")
        
        # Risk Group Logic from app.py
        risk_group = "Low Risk"
        if prob > 0.6:
            if clv > MEDIAN_CLV:
                risk_group = "High Value - At Risk"
            else:
                risk_group = "Low Value - At Risk"
        
        st.info(f"Segment: **{risk_group}**")
        
    # Visual gauge
    st.progress(float(prob))
