
import streamlit as st
import pandas as pd
import joblib

# Load saved files
model = joblib.load('KNN_heart.pkl')
scaler = joblib.load('scaler.pkl')
expected_columns = joblib.load('columns.pkl')

# App title
st.title("Heart Disease Prediction By Metro 📈")
st.markdown("Provide the following details to predict the likelihood of heart disease.")

# User inputs
age = st.slider("Age", 1, 100, 30)

sex = st.selectbox("Sex", ["Male", "Female"])

chest_pain_type = st.selectbox(
    "Chest Pain Type",
    ["Typical Angina", "Atypical Angina", "Non-Anginal Pain", "Asymptomatic"]
)

resting_bp = st.slider("Resting Blood Pressure (mm Hg)", 0, 200, 120)

cholesterol = st.slider("Cholesterol (mg/dl)", 0, 600, 200)

fasting_bs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", ["Yes", "No"])

resting_ecg = st.selectbox(
    "Resting ECG",
    ["Normal", "ST-T Wave Abnormality", "Left Ventricular Hypertrophy"]
)

max_hr = st.slider("Maximum Heart Rate Achieved", 0, 250, 150)

exercise_angina = st.selectbox("Exercise Induced Angina", ["Yes", "No"])

oldpeak = st.slider("Oldpeak", 0.0, 10.0, 1.0, 0.1)

slope = st.selectbox(
    "Slope of the peak exercise ST segment",
    ["Upsloping", "Flat", "Downsloping"]
)

# Prediction
if st.button("Predict"):

    raw_input = {
        'Age': age,
        'RestingBP': resting_bp,
        'Cholesterol': cholesterol,
        'FastingBS': 1 if fasting_bs == "Yes" else 0,
        'MaxHR': max_hr,
        'Oldpeak': oldpeak,
        'Sex_M': 1 if sex == "Male" else 0,
        'ChestPainType_ATA': int(chest_pain_type == "Atypical Angina"),
        'ChestPainType_NAP': int(chest_pain_type == "Non-Anginal Pain"),
        'ChestPainType_TA': int(chest_pain_type == "Typical Angina"),
        'RestingECG_Normal': int(resting_ecg == "Normal"),
        'RestingECG_ST': int(resting_ecg == "ST-T Wave Abnormality"),
        'ExerciseAngina_Y': int(exercise_angina == "Yes"),
        'ST_Slope_Flat': int(slope == "Flat"),
        'ST_Slope_Up': int(slope == "Upsloping")
    }

    input_df = pd.DataFrame([raw_input])

    for col in expected_columns:
        if col not in input_df.columns:
            input_df[col] = 0

    input_df = input_df[expected_columns]

    scaled_input = scaler.transform(input_df)

    prediction = model.predict(scaled_input)[0]

    if prediction == 1:
        st.error("I'm sorry buddy 😬 The model flagged a possible heart disease. Get it checked!")
else:
    st.success("You're good to go, big guy! 😎 The model didn't flag heart disease.")