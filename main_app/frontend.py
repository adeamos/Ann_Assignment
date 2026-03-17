import streamlit as st
import numpy as np
import joblib

# Configure the Streamlit page
st.set_page_config(page_title="Housing Price Predictor", page_icon="🏡", layout="centered")

# Load the model and scaler only once and cache them in memory for performance
@st.cache_resource
def load_assets():
    model = joblib.load('housing_model.joblib')
    scaler = joblib.load('scaler.joblib')
    return model, scaler

# Attempt to load assets
try:
    model, scaler = load_assets()
    assets_loaded = True
except Exception as e:
    assets_loaded = False
    st.error("Error loading the model or scaler. Please make sure you have run `python train.py` first to generate `housing_model.joblib` and `scaler.joblib`.")
    st.exception(e)

st.title("🏡 California Housing Price Predictor")
st.markdown("This app uses a trained **Artificial Neural Network (Multi-Layer Perceptron)** to predict median house values based on the California Housing Dataset.")

if assets_loaded:
    st.sidebar.header("Enter Housing Features")
    
    # Input fields for all 8 features of the California housing dataset
    MedInc = st.sidebar.number_input("Median Income (in $10k)", min_value=0.0, max_value=20.0, value=3.5, step=0.1)
    HouseAge = st.sidebar.number_input("House Age (years)", min_value=1.0, max_value=100.0, value=28.0, step=1.0)
    AveRooms = st.sidebar.number_input("Average Rooms per Dwelling", min_value=1.0, max_value=20.0, value=5.0, step=0.1)
    AveBedrms = st.sidebar.number_input("Average Bedrooms per Dwelling", min_value=0.5, max_value=10.0, value=1.0, step=0.1)
    Population = st.sidebar.number_input("Block Population", min_value=10.0, max_value=50000.0, value=1000.0, step=10.0)
    AveOccup = st.sidebar.number_input("Average House Occupancy", min_value=1.0, max_value=20.0, value=3.0, step=0.1)
    Latitude = st.sidebar.number_input("Latitude", min_value=32.0, max_value=42.0, value=35.0, step=0.1)
    Longitude = st.sidebar.number_input("Longitude", min_value=-125.0, max_value=-114.0, value=-119.0, step=0.1)

    # Predict button
    if st.button("Predict Price", type="primary"):
        with st.spinner('Calculating prediction...'):
            # 1. Create input array exactly as the model expects
            input_data = np.array([[MedInc, HouseAge, AveRooms, AveBedrms, Population, AveOccup, Latitude, Longitude]])
            
            # 2. Scale the input using the scaler fitted during training
            scaled_input = scaler.transform(input_data)
            
            # 3. Make prediction
            prediction = model.predict(scaled_input)
            
            # 4. Display the result (the target is represented in units of $100,000)
            predicted_price = prediction[0] * 100000
            
            st.success(f"### Estimated Median House Value: **${predicted_price:,.2f}**")
            
    st.markdown("---")
    st.caption("Developed with Streamlit and Scikit-learn")
