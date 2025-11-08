"""
app.py
------
Heart Disease Prediction Dashboard (Enhanced Clinical Version)
Built with Deep Neural Network (Keras) + Streamlit

🌟 Improvements Made
✅ Added detailed medical explanations for each input
✅ Used tooltips (help) so users can hover to understand terms
✅ Used sliders and dropdowns for better UX
✅ Grouped related fields for clarity
✅ Added icons, spacing, and markdown formatting
✅ Color-coded risk levels and retraining option
"""

import os
import sys
import joblib
import tensorflow as tf
import pandas as pd
import streamlit as st

# Add src folder to system path
sys.path.append(os.path.join(os.getcwd(), "src"))
from train_model import train_and_save
from download_data import download_heart_disease_data

# -----------------------------------------------------------
# Streamlit Page Config
# -----------------------------------------------------------
st.set_page_config(
    page_title="Heart Disease Prediction Dashboard",
    page_icon="❤️",
    layout="centered",
)

st.markdown(
    """
    <h1 style='text-align:center; color:#ffffff;'>💓 Heart Disease Prediction Dashboard</h1>
    <p style='text-align:center; color:#cccccc;'>
        This AI-powered tool helps assess heart disease risk using a trained Deep Neural Network (ANN).
        Simply enter patient data to get instant predictions and recommendations.
    </p>
    """,
    unsafe_allow_html=True
)

# -----------------------------------------------------------
# File Paths
# -----------------------------------------------------------
DATA_PATH = "data/heart_cleveland.csv"
MODEL_PATH = "model/heart_model.h5"
PREP_PATH = "model/preprocess.pkl"

# -----------------------------------------------------------
# Auto-Download Dataset
# -----------------------------------------------------------
if not os.path.exists(DATA_PATH):
    st.info("📥 Dataset not found — downloading automatically...")
    try:
        download_heart_disease_data()
        st.success("✅ Dataset downloaded successfully!")
    except Exception as e:
        st.error(f"❌ Could not download dataset automatically: {e}")

# -----------------------------------------------------------
# Load or Train Model
# -----------------------------------------------------------
model, prep = None, None
try:
    if os.path.exists(MODEL_PATH) and os.path.exists(PREP_PATH):
        model = tf.keras.models.load_model(MODEL_PATH)
        prep = joblib.load(PREP_PATH)
    else:
        st.warning("⚠️ Model not found — training a new one automatically...")
        train_and_save()
        model = tf.keras.models.load_model(MODEL_PATH)
        prep = joblib.load(PREP_PATH)
except Exception as e:
    st.error(f"❌ Error loading or training model: {e}")

# -----------------------------------------------------------
# Instructions
# -----------------------------------------------------------
with st.expander("📘 How to Use This Dashboard", expanded=False):
    st.markdown("""
    **Step 1:** Enter the patient’s medical and lifestyle information.  
    **Step 2:** Click **🔍 Predict Risk** to get the model’s prediction.  
    **Step 3:** View the **Low / Moderate / High Risk** result with color-coded visuals.  
    **Step 4:** Click **🔄 Retrain Model** below if you’d like to rebuild the model.  

    **Risk Levels:**
    - 🟢 Low Risk: Probability < 33%
    - 🟠 Moderate Risk: 33%–66%
    - 🔴 High Risk: Probability ≥ 66%
    """)

# -----------------------------------------------------------
# Input Section
# -----------------------------------------------------------
st.markdown("## 🩺 Patient Health Information")

with st.form("patient_form"):
    st.markdown("### ⚙️ Basic Clinical Parameters")
    col1, col2 = st.columns(2)

    with col1:
        age = st.slider("Age (years)", 20, 100, 50, help="Age is one of the primary risk factors for heart disease.")
        sex = st.selectbox("Sex", ["Male", "Female"], help="Male patients typically have higher heart disease risk.")
        cp = st.selectbox(
            "Chest Pain Type (0–3)",
            ["0: Typical Angina", "1: Atypical Angina", "2: Non-Anginal Pain", "3: Asymptomatic"],
            help="Chest pain type gives clues about cardiac conditions."
        )
        trestbps = st.slider(
            "Resting Blood Pressure (mm Hg)", 80, 200, 120,
            help="Higher blood pressure increases strain on the heart."
        )
        chol = st.slider(
            "Serum Cholesterol (mg/dl)", 100, 600, 200,
            help="Elevated cholesterol can lead to plaque buildup in arteries."
        )

    with col2:
        thalach = st.slider(
            "Max Heart Rate Achieved", 60, 220, 150,
            help="Maximum heart rate achieved during exercise stress test."
        )
        fbs = st.radio("Fasting Blood Sugar > 120 mg/dl?", ["No", "Yes"], help="High fasting blood sugar indicates possible diabetes.")
        restecg = st.selectbox(
            "Resting ECG Results (0–2)",
            ["0: Normal", "1: ST-T Abnormality", "2: Left Ventricular Hypertrophy"],
            help="Resting ECG measures heart's electrical activity."
        )
        exang = st.radio("Exercise Induced Angina", ["No", "Yes"], help="Chest pain during exercise indicates possible heart issues.")
        oldpeak = st.slider(
            "ST Depression Induced by Exercise", 0.0, 6.0, 1.0,
            help="Lower values are better; higher indicates reduced blood flow."
        )

    st.markdown("### 💓 Exercise & ECG Indicators")
    col3, col4 = st.columns(2)
    with col3:
        slope = st.selectbox(
            "Slope of Peak Exercise ST Segment (0–2)",
            ["0: Upsloping", "1: Flat", "2: Downsloping"],
            help="Downsloping ST segments suggest heart abnormalities."
        )
        ca = st.selectbox(
            "Number of Major Vessels (0–4)",
            [0, 1, 2, 3, 4],
            help="Counts visible vessels via fluoroscopy. More vessels = higher risk."
        )
    with col4:
        thal = st.selectbox(
            "Thalassemia (0–2)",
            ["0: Normal", "1: Fixed Defect", "2: Reversible Defect"],
            help="Blood disorder affecting oxygen transport efficiency."
        )
        bmi = st.slider(
            "Body Mass Index (BMI)", 10.0, 50.0, 25.0,
            help="A measure of body fat. BMI > 30 = obesity (high risk)."
        )

    st.markdown("### 🧬 Lifestyle & Medical History")
    col5, col6 = st.columns(2)
    with col5:
        smoking = st.radio("Smoking Habit", ["No", "Yes"], help="Smoking is a major modifiable risk factor for heart disease.")
        diabetes = st.radio("Diabetes Diagnosis", ["No", "Yes"], help="Diabetes increases risk of vascular complications.")
    with col6:
        family_history = st.radio(
            "Family History of Heart Disease",
            ["No", "Yes"],
            help="Having close relatives with heart disease increases your genetic risk."
        )

    submitted = st.form_submit_button("🔍 Predict Risk")

# -----------------------------------------------------------
# Prediction Logic
# -----------------------------------------------------------
if submitted:
    if model is not None and prep is not None:
        # Map user-friendly inputs to numeric model format
        sex = 1 if sex == "Male" else 0
        fbs = 1 if fbs == "Yes" else 0
        exang = 1 if exang == "Yes" else 0
        smoking = 1 if smoking == "Yes" else 0
        diabetes = 1 if diabetes == "Yes" else 0
        family_history = 1 if family_history == "Yes" else 0
        cp = int(cp[0])
        restecg = int(restecg[0])
        slope = int(slope[0])
        thal = int(thal[0])

        input_data = pd.DataFrame([{
            "age": age, "sex": sex, "cp": cp, "trestbps": trestbps, "chol": chol,
            "fbs": fbs, "restecg": restecg, "thalach": thalach, "exang": exang,
            "oldpeak": oldpeak, "slope": slope, "ca": ca, "thal": thal,
            "bmi": bmi, "smoking": smoking, "diabetes": diabetes, "family_history": family_history
        }])

        # Align columns with preprocessor
        input_data = input_data.reindex(columns=prep.feature_names_in_, fill_value=0)
        scaled = prep.transform(input_data)
        probability = float(model.predict(scaled)[0][0])

        # Risk Classification
        if probability < 0.33:
            risk_label, color = "🟢 Low Risk", "#00C851"
        elif probability < 0.66:
            risk_label, color = "🟠 Moderate Risk", "#ffbb33"
        else:
            risk_label, color = "🔴 High Risk", "#ff4444"

        st.markdown("---")
        st.subheader("📊 Prediction Result")
        st.markdown(
            f"""
            <div style='text-align:center; background-color:{color};
                        padding:20px; border-radius:15px; color:white;'>
                <h2>{risk_label}</h2>
                <p><b>Predicted Probability:</b> {probability:.2%}</p>
            </div>
            """,
            unsafe_allow_html=True
        )
    else:
        st.error("❌ Model not loaded properly. Try retraining below.")

# -----------------------------------------------------------
# Retrain Model
# -----------------------------------------------------------
st.markdown("---")
if st.button("🔄 Retrain Model"):
    with st.spinner("Retraining model... please wait"):
        try:
            train_and_save()
            model = tf.keras.models.load_model(MODEL_PATH)
            prep = joblib.load(PREP_PATH)
            st.success("✅ Model retrained successfully!")
        except Exception as e:
            st.error(f"❌ Error retraining model: {e}")
