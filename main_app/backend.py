from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
import tensorflow as tf

# Load trained ANN model
model = tf.keras.models.load_model("model.h5")

# Initialize app
app = FastAPI()

# Input schema
class InputData(BaseModel):
    feature1: float
    feature2: float
    feature3: float
    feature4: float

# Home route
@app.get("/")
def home():
    return {"message": "ANN FastAPI backend running"}

# Prediction route
@app.post("/predict")
def predict(data: InputData):
    
    # Convert input into model format
    input_array = np.array([
        [data.feature1, data.feature2, data.feature3, data.feature4]
    ])

    # Predict
    prediction = model.predict(input_array)

    # Return result
    return {
        "prediction": float(prediction[0][0])
    }