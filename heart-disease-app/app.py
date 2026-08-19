import streamlit as st
import pandas as pd
import joblib
import os

# ---------- Page setup ----------
st.set_page_config(page_title="Heart Disease Risk Predictor", page_icon="❤️", layout="centered")

st.title("❤️ Heart Disease Risk Predictor")
st.write(
    "This app uses a **Logistic Regression** model trained on the UCI Cleveland "
    "Heart Disease dataset to estimate the likelihood of heart disease based on "
    "clinical parameters."
)
st.caption(
    "⚠️ Educational project only — not a medical diagnostic tool. "
    "Always consult a qualified healthcare professional."
)

# ---------- Load model ----------
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "heart-disease-logreg-model.pkl")

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

FEATURE_ORDER = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal",
]

# ---------- Input form ----------
st.header("Patient Details")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=1, max_value=120, value=50)
    sex = st.selectbox("Sex", options=[("Female", 0), ("Male", 1)], format_func=lambda x: x[0])
    cp = st.selectbox(
        "Chest Pain Type",
        options=[
            ("Typical angina", 0),
            ("Atypical angina", 1),
            ("Non-anginal pain", 2),
            ("Asymptomatic", 3),
        ],
        format_func=lambda x: x[0],
    )
    trestbps = st.number_input("Resting Blood Pressure (mm Hg)", min_value=80, max_value=220, value=120)
    chol = st.number_input("Serum Cholesterol (mg/dl)", min_value=100, max_value=600, value=200)
    fbs = st.selectbox(
        "Fasting Blood Sugar > 120 mg/dl",
        options=[("No", 0), ("Yes", 1)],
        format_func=lambda x: x[0],
    )
    restecg = st.selectbox(
        "Resting ECG Results",
        options=[
            ("Normal", 0),
            ("ST-T wave abnormality", 1),
            ("Left ventricular hypertrophy", 2),
        ],
        format_func=lambda x: x[0],
    )

with col2:
    thalach = st.number_input("Max Heart Rate Achieved", min_value=60, max_value=220, value=150)
    exang = st.selectbox(
        "Exercise Induced Angina",
        options=[("No", 0), ("Yes", 1)],
        format_func=lambda x: x[0],
    )
    oldpeak = st.number_input("ST Depression (oldpeak)", min_value=0.0, max_value=10.0, value=1.0, step=0.1)
    slope = st.selectbox(
        "Slope of Peak Exercise ST Segment",
        options=[
            ("Upsloping", 0),
            ("Flat", 1),
            ("Downsloping", 2),
        ],
        format_func=lambda x: x[0],
    )
    ca = st.selectbox("Number of Major Vessels Colored by Fluoroscopy", options=[0, 1, 2, 3, 4])
    thal = st.selectbox(
        "Thalassemia",
        options=[
            ("Normal", 1),
            ("Fixed defect", 2),
            ("Reversible defect", 3),
        ],
        format_func=lambda x: x[0],
    )

# ---------- Predict ----------
if st.button("Predict", type="primary"):
    input_dict = {
        "age": age,
        "sex": sex[1],
        "cp": cp[1],
        "trestbps": trestbps,
        "chol": chol,
        "fbs": fbs[1],
        "restecg": restecg[1],
        "thalach": thalach,
        "exang": exang[1],
        "oldpeak": oldpeak,
        "slope": slope[1],
        "ca": ca,
        "thal": thal[1],
    }
    input_df = pd.DataFrame([input_dict])[FEATURE_ORDER]

    prediction = model.predict(input_df)[0]
    proba = model.predict_proba(input_df)[0][1]

    st.header("Result")
    if prediction == 1:
        st.error(f"⚠️ Higher likelihood of heart disease — predicted probability: **{proba:.1%}**")
    else:
        st.success(f"✅ Lower likelihood of heart disease — predicted probability: **{proba:.1%}**")

    st.progress(float(proba))

    with st.expander("See input values sent to the model"):
        st.dataframe(input_df)

st.divider()
st.caption("Built with Streamlit · Model: scikit-learn LogisticRegression · Dataset: UCI Cleveland Heart Disease")