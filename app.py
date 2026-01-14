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
        text-align: center;
    }

    .benign {
        background-color: #d0f0c0;
        color: #2e7d32;
        border: 2px solid #2e7d32;
    }

    .malignant {
        background-color: #ffcccc;
        color: #c62828;
        border: 2px solid #c62828;
    }

    /* Confidence info */
    .confidence {
        background-color: #e3f2fd;
        color: #0d47a1;
        padding: 8px;
        border-radius: 5px;
        font-weight: bold;
        margin-top: 5px;
        text-align: center;
    }
    </style>
""", unsafe_allow_html=True)

# -------------------------------
# Title
# -------------------------------
st.markdown('<h1 class="stTitle">🩺 Breast Cancer Wisconsin Diagnostic Classifier</h1>', unsafe_allow_html=True)

# -------------------------------
# Sidebar - Model Selection
# -------------------------------
st.sidebar.header("Model Configuration")

model_type = st.sidebar.selectbox(
    "Select Classifier",
    ("Decision Tree", "Random Forest", "Naive Bayes")
)

# -------------------------------
# Load Model Logic
# -------------------------------
@st.cache_resource
def load_selected_model(model_name):
    # Mapping selection to file names
    # Ensure these .pkl files exist in the same directory or adjust path (e.g. "./models/...")
    if model_name == "Decision Tree":
        return joblib.load("./models/decision_tree_model.pkl")
    elif model_name == "Random Forest":
        return joblib.load("./models/random_forest_model.pkl")
    elif model_name == "Naive Bayes":
        return joblib.load("./models/naive_bayes_model.pkl")
    return None

try:
    model = load_selected_model(model_type)
except FileNotFoundError:
    st.error(f"Could not find the file for **{model_type}**. Please ensure you have run the notebook to generate the .pkl files.")
    st.stop()

# -------------------------------
# Load Dataset (for feature names & ranges)
# -------------------------------
# We use the sklearn loader here just to get the feature names and typical ranges for the sliders
data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)

# -------------------------------
# Sidebar - User Input
# -------------------------------
st.sidebar.header("Input Features")

user_input = {}
# Create sliders for all features
for feature in data.feature_names:
    user_input[feature] = st.sidebar.slider(
        label=feature,
        min_value=float(df[feature].min()),
        max_value=float(df[feature].max()),
        value=float(df[feature].mean())
    )

# Convert dictionary to DataFrame
input_df = pd.DataFrame([user_input])

# -------------------------------
# Main Page Content
# -------------------------------
st.markdown(f"### Current Model: **{model_type}**")

col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Patient Data")
    st.dataframe(input_df, use_container_width=True)

with col2:
    st.subheader("Diagnostics")
    
    if st.button("Analyze Sample", type="primary", use_container_width=True):
        
        # -------------------------------
        # Prediction
        # -------------------------------
        # Models trained with LabelEncoder: 0 = Benign, 1 = Malignant
        prediction_val = model.predict(input_df)[0]
        
        # -------------------------------
        # Prediction Probability
        # -------------------------------
        confidence = 0.0
        if hasattr(model, "predict_proba"):
            prob = model.predict_proba(input_df)[0]
            confidence = np.max(prob) * 100
        
        # -------------------------------
        # Output Display
        # -------------------------------
        if prediction_val == 1: # Malignant
            st.markdown(f'<div class="prediction-box malignant">🚨 <strong>Malignant</strong><br>(Cancer Detected)</div>', unsafe_allow_html=True)
        else: # Benign
            st.markdown(f'<div class="prediction-box benign">✅ <strong>Benign</strong><br>(No Cancer Detected)</div>', unsafe_allow_html=True)

        if confidence > 0:
            st.markdown(f'<div class="confidence">Confidence: {confidence:.2f}%</div>', unsafe_allow_html=True)

st.markdown("---")
st.caption(f"Prediction powered by {model_type} model.")