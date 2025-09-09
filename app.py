import streamlit as st
import tensorflow as tf
import numpy as np

# Load model
model = tf.keras.models.load_model("model.h5", compile=False)

st.title("Sleep Quality Predictor")

# Numeric inputs only
hours_sleep = st.number_input("Hours of sleep:", min_value=0.0, max_value=24.0, step=0.5)
cups_coffee = st.number_input("Cups of coffee:", min_value=0, max_value=10, step=1)
screen_time = st.number_input("Screen time in minutes before bed:", min_value=0, max_value=600, step=5)

if st.button("Predict"):
    input_array = np.array([[hours_sleep, cups_coffee, screen_time]])
    prediction = model.predict(input_array, verbose=0)
    st.write(f"Predicted sleep quality score: {prediction[0][0]:.2f}/100")
