import pickle
import numpy as np
import streamlit as st

with open("cancer_model.pkl", "rb") as f:
    saved = pickle.load(f)

model = saved["model"]
scaler = saved["scaler"]
feature_names = saved["features"]

st.title("Breast Cancer Predictor")
st.write("Move the sliders to match a cell nucleus measurement, then click Predict.")

inputs = {}
for name in feature_names:
    if "radius" in name:
        min_val, max_val, default = 6.0, 30.0, 14.0
    elif "texture" in name:
        min_val, max_val, default = 9.0, 40.0, 19.0
    elif "perimeter" in name:
        min_val, max_val, default = 40.0, 190.0, 80.0
    elif "area" in name:
        min_val, max_val, default = 140.0, 2500.0, 550.0
    else:
        min_val, max_val, default = 0.05, 0.2, 0.1

    inputs[name] = st.slider(name, min_val, max_val, default)

if st.button("Predict"):
    input_array = np.array([[inputs[name] for name in feature_names]])
    input_scaled = scaler.transform(input_array)
    prediction = model.predict(input_scaled)[0]
    proba = model.predict_proba(input_scaled)[0]

    if prediction == 0:
        label = "Malignant (Cancerous)"
    else:
        label = "Benign (Non-cancerous)"

    confidence = max(proba) * 100

    st.subheader(f"Result: **{label}**")
    st.write(f"Confidence: {confidence:.1f}%")
    st.write(f"Chance of being Malignant: {proba[0]:.2f}")
    st.write(f"Chance of being Benign: {proba[1]:.2f}")
