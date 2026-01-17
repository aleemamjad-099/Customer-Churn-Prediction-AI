# app.py mein ye copy karein
import streamlit as st
import numpy as np
import joblib
from tensorflow.keras.models import load_model

# Load Model aur Scaler (Sahi naam check kar len)
model = load_model("final_churn_model.keras")
scaler = joblib.load("final_scaler.pkl")

st.set_page_config(page_title="AI Churn Predictor", layout="centered")
st.title("🚀 Smart Customer Churn AI")

# User Inputs
col1, col2 = st.columns(2)
with col1:
    tenure = st.slider("Tenure (Months)", 1, 72, 12)
    monthly = st.number_input("Monthly Charges ($)", 18.0, 120.0, 50.0)
with col2:
    contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
    internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])

# Mapping for Model
contract_map = {"Month-to-month": 0, "One year": 1, "Two year": 2}
internet_map = {"DSL": 0, "Fiber optic": 1, "No": 2}

if st.button("Predict Churn Risk"):
    # Input taiyar karein
    features = np.array([[tenure, monthly, contract_map[contract], internet_map[internet]]])
    features_scaled = scaler.transform(features)
    
    # Prediction
    prob = model.predict(features_scaled)[0][0]
    
    st.markdown("---")
    st.subheader(f"Churn Probability: {prob:.2%}")
    st.progress(float(prob)) # Visual progress bar
    
    if prob > 0.5:
        st.error("⚠️ HIGH RISK: Customer is not loyal!")
    else:
        st.success("✅ LOW RISK: Customer is loyal .")