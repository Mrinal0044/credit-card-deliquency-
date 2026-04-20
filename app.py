import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load the trained model
@st.cache_resource
def load_model():
    return joblib.load('credit_card_final_model.pkl')

model = load_model()

st.set_page_config(page_title="Credit Guardian AI", layout="wide", page_icon="🏦")

st.title("🏦 Credit Guardian AI")
st.subheader("Predicting Credit Card Defaults using XGBoost & SMOTE")
st.markdown("""
Welcome to the live demo of our Credit Card Default Prediction architecture. 
Adjust the client financial parameters in the **sidebar** and click **Predict Risk** to evaluate their likelihood of defaulting on their next payment.
""")

# Build sidebar inputs
st.sidebar.header("Client Settings")
st.sidebar.markdown("Configure the 23 node parameters.")

with st.sidebar.expander("👤 Demographics", expanded=True):
    age = st.slider("Age", 18, 100, 30)
    sex = st.selectbox("Sex", options=[("Male", 1), ("Female", 2)], format_func=lambda x: x[0])[1]
    edu = st.selectbox("Education", options=[("Graduate School", 1), ("University", 2), ("High School", 3), ("Others", 4)], format_func=lambda x: x[0])[1]
    mar = st.selectbox("Marital Status", options=[("Married", 1), ("Single", 2), ("Others", 3)], format_func=lambda x: x[0])[1]

with st.sidebar.expander("💳 Credit Profile", expanded=True):
    limit_bal = st.number_input("Limit Balance (NT Dollar)", min_value=0, max_value=2000000, value=50000, step=10000)

with st.sidebar.expander("⏳ Repayment Status (Past 6 Months)", expanded=False):
    st.markdown("*Note: -1 = Pay Duly, 1+ = Months Delayed*")
    pay_0 = st.slider("PAY_0 (Last Month)", -2, 8, -1)
    pay_2 = st.slider("PAY_2", -2, 8, -1)
    pay_3 = st.slider("PAY_3", -2, 8, -1)
    pay_4 = st.slider("PAY_4", -2, 8, -1)
    pay_5 = st.slider("PAY_5", -2, 8, -1)
    pay_6 = st.slider("PAY_6", -2, 8, -1)

with st.sidebar.expander("🧾 Bill statements (Past 6 Months)", expanded=False):
    b1 = st.number_input("BILL_AMT1", value=0)
    b2 = st.number_input("BILL_AMT2", value=0)
    b3 = st.number_input("BILL_AMT3", value=0)
    b4 = st.number_input("BILL_AMT4", value=0)
    b5 = st.number_input("BILL_AMT5", value=0)
    b6 = st.number_input("BILL_AMT6", value=0)

with st.sidebar.expander("💵 Previous Payments (Past 6 Months)", expanded=False):
    p1 = st.number_input("PAY_AMT1", min_value=0, value=2000)
    p2 = st.number_input("PAY_AMT2", min_value=0, value=2000)
    p3 = st.number_input("PAY_AMT3", min_value=0, value=2000)
    p4 = st.number_input("PAY_AMT4", min_value=0, value=2000)
    p5 = st.number_input("PAY_AMT5", min_value=0, value=2000)
    p6 = st.number_input("PAY_AMT6", min_value=0, value=2000)

# Create the dataframe exactly matching the 23 ordered features
def construct_input_df():
    data = {
        'LIMIT_BAL': [limit_bal],
        'SEX': [sex],
        'EDUCATION': [edu],
        'MARRIAGE': [mar],
        'AGE': [age],
        'PAY_0': [pay_0],
        'PAY_2': [pay_2],
        'PAY_3': [pay_3],
        'PAY_4': [pay_4],
        'PAY_5': [pay_5],
        'PAY_6': [pay_6],
        'BILL_AMT1': [b1],
        'BILL_AMT2': [b2],
        'BILL_AMT3': [b3],
        'BILL_AMT4': [b4],
        'BILL_AMT5': [b5],
        'BILL_AMT6': [b6],
        'PAY_AMT1': [p1],
        'PAY_AMT2': [p2],
        'PAY_AMT3': [p3],
        'PAY_AMT4': [p4],
        'PAY_AMT5': [p5],
        'PAY_AMT6': [p6]
    }
    return pd.DataFrame(data)

st.markdown("---")

col1, col2 = st.columns([1, 1])

with col1:
    predict_btn = st.button("🔮 Predict Risk", use_container_width=True, type="primary")

if predict_btn:
    input_df = construct_input_df()
    
    # Generate Probability
    prob = model.predict_proba(input_df)[0][1]
    
    # We used our tuned hybrid which defaults at 0.50 essentially
    is_default = prob > 0.50
    
    with col2:
        if is_default:
            st.error(f"🚨 **High Risk Warning:** Client is predicted to DEFAULT.")
        else:
            st.success(f"✅ **Low Risk:** Client is likely to pay duly.")
            
    st.markdown("### Diagnosis Confidence Assessment")
    st.progress(float(prob))
    st.write(f"The algorithm is mathematically **{prob*100:.2f}% confident** a default represents the true path for this financial profile based on historical SMOTE-augmented patterns.")
