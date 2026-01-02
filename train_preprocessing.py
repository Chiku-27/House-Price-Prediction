import streamlit as st
import pandas as pd
import joblib

pipeline = joblib.load("house_price_pipeline.pkl")


# Page setup
st.set_page_config(page_title="House Price Predictor", page_icon="🏠")
st.title("🏠 House Price Prediction App")
st.write("Enter house details to predict the price")

# Load the trained pipeline
pipeline = joblib.load("house_price_pipeline.pkl")

# --- USER INPUTS ---
bedrooms = st.number_input("Bedrooms", min_value=1, max_value=10, value=2)
area = st.number_input("Area (sq ft)", min_value=300, max_value=5000, value=1000)
bathrooms = st.number_input("Bathrooms", min_value=1, max_value=5, value=2)
age = st.number_input("House Age (years)", min_value=0, max_value=50, value=5)

# Predict button
if st.button("Predict Price"):
    # Create DataFrame for pipeline
    input_df = pd.DataFrame([{
        "bedrooms": bedrooms,
        "area": area,
        "bathrooms": bathrooms,
        "age": age
    }])

    # Make prediction
    prediction = pipeline.predict(input_df)
    st.success(f"💰 Predicted House Price: ₹ {prediction[0]:,.2f}")