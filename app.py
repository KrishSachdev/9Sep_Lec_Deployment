import streamlit as st
import tensorflow as tf
import numpy as np

# Load the trained model
model = tf.keras.models.load_model("model.h5", compile=False)

st.title("TensorFlow Model Deployment with Streamlit")

# User input
user_input = st.number_input("Enter a value:", value=0.0)

if st.button("Predict"):
    input_array = np.array([[user_input]])
    prediction = model.predict(input_array)
    st.write("Prediction:", prediction[0][0])
