import streamlit as st
import pandas as pd
import numpy as np
import pickle
import tensorflow as tf
from sklearn.preprocessing import OneHotEncoder, LabelEncoder, StandardScaler

# -------------------------
# Load saved model and encoders
# -------------------------
model = tf.keras.models.load_model('model.h5')

with open('label_encoder_gender.pkl', 'rb') as file:
    label_encoder_gender = pickle.load(file)

with open('onehot_encoder_geo.pkl', 'rb') as file:
    onehot_encoder_geo = pickle.load(file)

with open('scaler.pkl', 'rb') as file:
    scaler = pickle.load(file)

# -------------------------
# Page Config and Styling
# -------------------------
st.set_page_config(page_title="💼 Customer Churn Prediction", page_icon="🔍", layout="wide")

st.markdown(
    """
    <style>
    body {
        background: linear-gradient(to right, #2b5876, #4e4376);
        color: white;
    }
    .stApp {
        background: linear-gradient(to right, #2b5876, #4e4376);
    }
    h1, h2, h3 {
        text-align: center;
        color: #FDFEFE;
    }
    .prediction-box {
        border-radius: 15px;
        padding: 25px;
        text-align: center;
        background-color: rgba(255, 255, 255, 0.1);
        color: white;
        box-shadow: 0px 4px 15px rgba(0,0,0,0.3);
    }
    </style>
    """,
    unsafe_allow_html=True
)

# -------------------------
# Title
# -------------------------
st.markdown("<h1>💼 Customer Churn Prediction Dashboard</h1>", unsafe_allow_html=True)
st.markdown("<h3>Predict whether a customer will leave your bank</h3>", unsafe_allow_html=True)
st.markdown("---")

# -------------------------
# Input Form Layout
# -------------------------
col1, col2 = st.columns(2)

with col1:
    geography = st.selectbox('🌍 Geography', onehot_encoder_geo.categories_[0])
    gender = st.selectbox('👤 Gender', label_encoder_gender.classes_)
    age = st.slider('🎂 Age', 18, 92, 30)
    tenure = st.slider('📅 Tenure (Years)', 0, 10, 5)
    num_of_products = st.slider('🛒 Number of Products', 1, 4, 1)

with col2:
    credit_score = st.number_input('💳 Credit Score', min_value=300, max_value=900, value=650)
    balance = st.number_input('💰 Account Balance', value=50000.0)
    estimated_salary = st.number_input('💼 Estimated Salary', value=60000.0)
    has_cr_card = st.selectbox('💳 Has Credit Card?', [0, 1])
    is_active_member = st.selectbox('🔥 Is Active Member?', [0, 1])

# -------------------------
# Prepare Input Data
# -------------------------
input_data = pd.DataFrame({
    'CreditScore': [credit_score],
    'Gender': [label_encoder_gender.transform([gender])[0]],
    'Age': [age],
    'Tenure': [tenure],
    'Balance': [balance],
    'NumOfProducts': [num_of_products],
    'HasCrCard': [has_cr_card],
    'IsActiveMember': [is_active_member],
    'EstimatedSalary': [estimated_salary]
})

geo_encode = onehot_encoder_geo.transform([[geography]])
geo_encoded_df = pd.DataFrame(geo_encode, columns=onehot_encoder_geo.get_feature_names_out(['Geography']))
input_data = pd.concat([input_data.reset_index(drop=True), geo_encoded_df], axis=1)
input_scaled = scaler.transform(input_data)

# -------------------------
# Prediction
# -------------------------
if st.button('🔍 Predict Churn'):
    prediction = model.predict(input_scaled)
    prediction_proba = prediction[0][0]
    st.markdown("---")

    if prediction_proba > 0.5:
        st.markdown(
            f"""
            <div class="prediction-box" style="background-color: rgba(255,0,0,0.4);">
                <h2>🚨 High Churn Risk!</h2>
                <h3>Probability: {prediction_proba:.2f}</h3>
                <p>The customer is <b>likely to churn</b>. Consider engagement strategies.</p>
            </div>
            """,
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f"""
            <div class="prediction-box" style="background-color: rgba(0,255,0,0.3);">
                <h2>✅ Low Churn Risk</h2>
                <h3>Probability: {prediction_proba:.2f}</h3>
                <p>The customer is <b>not likely to churn</b>. Keep up the good work!</p>
            </div>
            """,
            unsafe_allow_html=True
        )

# -------------------------
# Footer
# -------------------------
st.markdown("---")
st.markdown(
    "<p style='text-align:center; color: #CCCCCC;'>© 2025 Customer Churn Predictor | Built with ❤️ using Streamlit</p>",
    unsafe_allow_html=True
)
