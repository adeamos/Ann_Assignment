"""
FastAPI Backend for California Housing Price Prediction
This module provides REST API endpoints for predicting housing prices using an ANN model.
"""

import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import os
from typing import Optional

# Try to import TensorFlow/Keras, fall back to sklearn if not available
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense, Dropout
    USE_KERAS = True
except ImportError:
    from sklearn.neural_network import MLPRegressor
    USE_KERAS = False

app = FastAPI(
    title="California Housing Price Prediction API",
    description="API for predicting California housing prices using ANN",
    version="1.0.0"
)

# Global variables for model and preprocessing
model = None
scaler = None
label_encoder = None
feature_columns = ['longitude', 'latitude', 'housing_median_age', 'total_rooms', 
                   'total_bedrooms', 'population', 'households', 'median_income']

# Request model for prediction
class HousingFeatures(BaseModel):
    longitude: float
    latitude: float
    housing_median_age: float
    total_rooms: float
    total_bedrooms: float
    population: float
    households: float
    median_income: float
    ocean_proximity: Optional[str] = "NEAR BAY"

# Response model
class PredictionResponse(BaseModel):
    predicted_price: float
    model_type: str

@app.on_event("startup")
async def load_model_and_data():
    """Load or train the model on startup"""
    global model, scaler, label_encoder
    
    print("Loading data and training model...")
    
    # Load data
    df = pd.read_csv("housing_price.csv")
    
    # Handle missing values
    df = df.dropna()
    
    # Encode categorical variable
    label_encoder = LabelEncoder()
    df['ocean_proximity_encoded'] = label_encoder.fit_transform(df['ocean_proximity'])
    
    # Prepare features
    feature_cols = feature_columns + ['ocean_proximity_encoded']
    X = df[feature_cols].values
    y = df['median_house_value'].values
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train model
    if USE_KERAS:
        print("Training Keras ANN model...")
        model = Sequential([
            Dense(64, activation='relu', input_shape=(X_train_scaled.shape[1],)),
            Dropout(0.2),
            Dense(32, activation='relu'),
            Dropout(0.2),
            Dense(16, activation='relu'),
            Dense(1)
        ])
        
        model.compile(optimizer='adam', loss='mse', metrics=['mae'])
        
        early_stop = keras.callbacks.EarlyStopping(
            monitor='val_loss', patience=10, restore_best_weights=True
        )
        
        model.fit(
            X_train_scaled, y_train,
            epochs=100,
            batch_size=32,
            validation_split=0.2,
            callbacks=[early_stop],
            verbose=0
        )
        
        # Evaluate
        y_pred = model.predict(X_test_scaled, verbose=0).flatten()
        model_type = "Keras ANN"
    else:
        print("Training Sklearn MLP model...")
        model = MLPRegressor(
            hidden_layer_sizes=(64, 32, 16),
            activation='relu',
            solver='adam',
            max_iter=500,
            random_state=42,
            early_stopping=True,
            validation_fraction=0.2
        )
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        model_type = "Sklearn MLP"
    
    # Calculate metrics
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mse)
    
    print(f"Model trained successfully!")
    print(f"RMSE: ${rmse:,.2f}")
    print(f"R2 Score: {r2:.4f}")
    
    # Save model info
    app.state.model_type = model_type
    app.state.rmse = rmse
    app.state.r2 = r2

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "California Housing Price Prediction API",
        "version": "1.0.0",
        "endpoints": {
            "predict": "/predict - POST - Make a prediction",
            "model_info": "/model/info - GET - Get model information",
            "health": "/health - GET - Health check"
        }
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": model is not None
    }

@app.get("/model/info")
async def model_info():
    """Get model information"""
    return {
        "model_type": getattr(app.state, "model_type", "Unknown"),
        "rmse": getattr(app.state, "rmse", None),
        "r2_score": getattr(app.state, "r2", None),
        "features": feature_columns + ["ocean_proximity"]
    }

@app.post("/predict", response_model=PredictionResponse)
async def predict_housing_price(features: HousingFeatures):
    """
    Predict housing price based on input features
    """
    if model is None or scaler is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")
    
    try:
        # Prepare input data
        ocean_encoded = label_encoder.transform([features.ocean_proximity])[0]
        
        input_data = np.array([[
            features.longitude,
            features.latitude,
            features.housing_median_age,
            features.total_rooms,
            features.total_bedrooms,
            features.population,
            features.households,
            features.median_income,
            ocean_encoded
        ]])
        
        # Scale input
        input_scaled = scaler.transform(input_data)
        
        # Predict
        if USE_KERAS:
            prediction = model.predict(input_scaled, verbose=0)[0][0]
        else:
            prediction = model.predict(input_scaled)[0]
        
        return PredictionResponse(
            predicted_price=float(prediction),
            model_type=getattr(app.state, "model_type", "Unknown")
        )
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction error: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
