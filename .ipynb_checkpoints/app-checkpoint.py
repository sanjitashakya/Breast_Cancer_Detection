import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.datasets import load_breast_cancer

# -------------------------------
# Page Config
# -------------------------------
st.set_page_config(
    page_title="Breast Cancer Classifier",
    layout="wide"
)

# -------------------------------
# CSS Styling
# -------------------------------
st.markdown("""
    <style>
    /* Page background */
    .stApp {
        background-color: #f0f8ff;
        color: #0f1c2c;
        font-family: 'Segoe UI', sans-serif;
    }

    /* Title styling */
    .stTitle {
        color: #d32f2f;
        font-size: 36px;
        font-weight: bold;
        text-align: center;
    }

    /* Sidebar header */
    .css-1d391kg h2 {
        color: #1976d2;
    }

    /* Slider labels */
    .stSlider > div:first-child {
        color: #1976d2;
        font-weight: bold;
    }

    /* Prediction box */
    .prediction-box {
        padding: 15px;
        border-radius: 10px;
        margin-top: 10px;
        font-size: 18px;
    }

    .benign {
        background-color: #d0f0c0;
        color: #2e7d32;
    }

    .malignant {
        background-color: #ffcccc;
        color: #c62828;
    }

    .unknown {
        background-color: #fff3e0;
        color: #ef6c00;
    }

    /* Confidence info */
    .confidence {
        background-color: #e3f2fd;
        color: #0d47a1;
        padding: 8px;
        border-radius: 5px;
        font-weight: bold;
        margin-top: 5px;
    }
    </style>
""", unsafe_allow_html=True)

# -------------------------------
# Title
# -------------------------------
st.markdown('<h1 class="stTitle">🩺 Breast Cancer Wisconsin Diagnostic Classifier</h1>', unsafe_allow_html=True)

# -------------------------------
# Load Model
# -------------------------------
@st.cache_resource
def load_model():
    return joblib.load("model.pkl")

model = load_model()

# -------------------------------
# Load Dataset (for feature names & ranges)
# -------------------------------
data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)

# -------------------------------
# Sidebar - User Input
# -------------------------------
st.sidebar.header("Input Features")

user_input = {}
for feature in data.feature_names:
    user_input[feature] = st.sidebar.slider(
        label=feature,
        min_value=float(df[feature].min()),
        max_value=float(df[feature].max()),
        value=float(df[feature].mean())
    )

input_df = pd.DataFrame([user_input])

# -------------------------------
# Show Input
# -------------------------------
st.subheader("Your Input Data")
st.dataframe(input_df, use_container_width=True)

# -------------------------------
# Prediction
# -------------------------------
prediction = model.predict(input_df)[0]   # 'B' or 'M'

# -------------------------------
# Prediction Probability
# -------------------------------
confidence = None
if hasattr(model, "predict_proba"):
    prob = model.predict_proba(input_df)[0]
    confidence = np.max(prob) * 100

# -------------------------------
# Output
# -------------------------------
st.subheader("Prediction Result")

if prediction == "M":
    st.markdown(f'<div class="prediction-box malignant">🚨 Malignant (Cancer Detected)</div>', unsafe_allow_html=True)
elif prediction == "B":
    st.markdown(f'<div class="prediction-box benign">✅ Benign (No Cancer Detected)</div>', unsafe_allow_html=True)
else:
    st.markdown(f'<div class="prediction-box unknown">⚠️ Unknown prediction: {prediction}</div>', unsafe_allow_html=True)

if confidence is not None:
    st.markdown(f'<div class="confidence">Model Confidence: {confidence:.2f}%</div>', unsafe_allow_html=True)

st.markdown("---")
st.caption("Prediction powered by a trained ML model (model.pkl)")
