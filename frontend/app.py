"""
Streamlit Frontend for California Housing Price Prediction
This module provides a web interface for predicting housing prices.
"""

import streamlit as st
import requests
import pandas as pd
import numpy as np
from typing import Optional

# Configure page
st.set_page_config(
    page_title="California Housing Price Predictor",
    page_icon="🏠",
    layout="wide"
)

# API URL
API_URL = "http://localhost:8000"

def check_api_health() -> bool:
    """Check if the API is running"""
    try:
        response = requests.get(f"{API_URL}/health", timeout=5)
        return response.status_code == 200
    except:
        return False

def get_model_info():
    """Get model information from API"""
    try:
        response = requests.get(f"{API_URL}/model/info", timeout=10)
        if response.status_code == 200:
            return response.json()
    except Exception as e:
        st.error(f"Error connecting to API: {e}")
    return None

def make_prediction(features: dict) -> Optional[dict]:
    """Make prediction using the API"""
    try:
        response = requests.post(f"{API_URL}/predict", json=features, timeout=30)
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"Prediction error: {response.text}")
    except Exception as e:
        st.error(f"Error making prediction: {e}")
    return None

# Sidebar
st.sidebar.title("🏠 Housing Predictor")
st.sidebar.info(
    "This app predicts California housing prices using an Artificial Neural Network (ANN)."
)

# Main content
st.title("🏠 California Housing Price Prediction")
st.markdown("---")

# Check API connection
if not check_api_health():
    st.warning("⚠️ API is not running. Please start the backend server:")
    st.code("uvicorn backend.main:app --reload", language="bash")
    st.markdown("Or run:")
    st.code("python -m uvicorn backend.main:app --reload", language="bash")
else:
    # Get model info
    model_info = get_model_info()
    
    if model_info:
        st.success("✅ Connected to API successfully!")
        
        # Display model metrics
        with st.expander("📊 Model Information"):
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Model Type", model_info.get("model_type", "Unknown"))
            with col2:
                st.metric("RMSE", f"${model_info.get('rmse', 0):,.2f}")
            with col3:
                st.metric("R² Score", f"{model_info.get('r2_score', 0):.4f}")
    else:
        st.warning("⚠️ Could not load model information")

st.markdown("---")

# Input form
st.header("📝 Enter Housing Features")

col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("Location")
    longitude = st.number_input(
        "Longitude", 
        min_value=-125.0, 
        max_value=-114.0, 
        value=-122.4,
        step=0.1,
        help="West is negative, East is positive"
    )
    latitude = st.number_input(
        "Latitude", 
        min_value=32.0, 
        max_value=42.0, 
        value=37.8,
        step=0.1,
        help="South is lower, North is higher"
    )
    ocean_proximity = st.selectbox(
        "Ocean Proximity",
        ["NEAR BAY", "NEAR OCEAN", "INLAND", "ISLAND", "<1H OCEAN"],
        index=0,
        help="Proximity to the ocean"
    )

with col2:
    st.subheader("Property Details")
    housing_median_age = st.slider(
        "Housing Median Age (years)",
        min_value=1,
        max_value=52,
        value=20,
        help="Median age of houses in the area"
    )
    total_rooms = st.number_input(
        "Total Rooms",
        min_value=1,
        max_value=40000,
        value=2000,
        step=1,
        help="Total number of rooms in the area"
    )
    total_bedrooms = st.number_input(
        "Total Bedrooms",
        min_value=1,
        max_value=10000,
        value=500,
        step=1,
        help="Total number of bedrooms in the area"
    )

with col3:
    st.subheader("Population & Income")
    population = st.number_input(
        "Population",
        min_value=1,
        max_value=50000,
        value=1500,
        step=1,
        help="Total population in the area"
    )
    households = st.number_input(
        "Households",
        min_value=1,
        max_value=10000,
        value=600,
        step=1,
        help="Total number of households in the area"
    )
    median_income = st.slider(
        "Median Income (in $10,000s)",
        min_value=0.0,
        max_value=15.0,
        value=3.5,
        step=0.1,
        help="Median income in the area (in $10,000s)"
    )

# Create features dictionary
features = {
    "longitude": longitude,
    "latitude": latitude,
    "housing_median_age": housing_median_age,
    "total_rooms": total_rooms,
    "total_bedrooms": total_bedrooms,
    "population": population,
    "households": households,
    "median_income": median_income,
    "ocean_proximity": ocean_proximity
}

st.markdown("---")

# Prediction button
if st.button("🚀 Predict Price", type="primary", use_container_width=True):
    with st.spinner("Making prediction..."):
        result = make_prediction(features)
        
        if result:
            st.markdown("---")
            st.header("💰 Prediction Result")
            
            # Display prediction
            predicted_price = result.get("predicted_price", 0)
            
            col1, col2 = st.columns([1, 2])
            
            with col1:
                st.metric(
                    label="Predicted Median House Value",
                    value=f"${predicted_price:,.2f}",
                    delta=None
                )
            
            with col2:
                # Create a visual gauge-like display
                price_range = (0, 500001)
                percentage = min(max(predicted_price / price_range[1], 0), 1)
                
                st.progress(percentage)
                
                if predicted_price < 100000:
                    st.success("💚 Affordable")
                elif predicted_price < 250000:
                    st.info("💙 Moderate")
                elif predicted_price < 400000:
                    st.warning("🧡 High")
                else:
                    st.error("❤️ Premium")
            
            # Additional info
            st.caption(f"Model used: {result.get('model_type', 'Unknown')}")

# Sample data section
st.markdown("---")
with st.expander("📋 Sample Data (from dataset)"):
    st.markdown("Here are some sample values from the training dataset:")
    
    sample_data = pd.DataFrame({
        "Feature": ["Longitude", "Latitude", "Housing Median Age", "Total Rooms", 
                    "Total Bedrooms", "Population", "Households", "Median Income"],
        "Min": [-124.35, 32.54, 1, 2, 1, 3, 1, 0.4999],
        "Max": [-114.31, 41.95, 52, 39320, 6445, 35682, 6082, 15.0001],
        "Mean": [-119.57, 35.63, 28.6, 2635.8, 537.9, 1425.5, 499.5, 3.87]
    })
    st.table(sample_data)

# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: gray;'>
        <p>California Housing Price Prediction using ANN</p>
        <p>Built with FastAPI + Streamlit</p>
    </div>
    """, 
    unsafe_allow_html=True
)
