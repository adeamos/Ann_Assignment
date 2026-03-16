# California Housing Price Prediction

A web application that predicts California housing prices using an Artificial Neural Network (ANN). Built with **FastAPI** for the backend API and **Streamlit** for the frontend interface.

## 📁 Project Structure

```
ANN_ASSIGNMENT/
├── backend/
│   └── main.py          # FastAPI backend with ANN model
├── frontend/
│   └── app.py           # Streamlit frontend interface
├── housing_price.csv    # California housing dataset
├── requirements.txt     # Python dependencies
├── .gitignore          # Git ignore file
└── README.md           # This file
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Start the Backend API

```bash
# From the project root directory
uvicorn backend.main:app --reload

# Or alternatively
python -m uvicorn backend.main:app --reload
```

The API will start at `http://localhost:8000`

### 3. Start the Frontend

In a new terminal:

```bash
streamlit run frontend/app.py
```

The Streamlit app will open at `http://localhost:8501`

## 📊 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Root endpoint with API info |
| `/health` | GET | Health check |
| `/model/info` | GET | Get model information and metrics |
| `/predict` | POST | Make a housing price prediction |

## 🔧 Example Prediction Request

```python
import requests

features = {
    "longitude": -122.4,
    "latitude": 37.8,
    "housing_median_age": 20,
    "total_rooms": 2000,
    "total_bedrooms": 500,
    "population": 1500,
    "households": 600,
    "median_income": 3.5,
    "ocean_proximity": "NEAR BAY"
}

response = requests.post("http://localhost:8000/predict", json=features)
print(response.json())
```

## 🧠 Model Details

- **Algorithm**: Artificial Neural Network (ANN)
- **Features**: 9 input features including location, housing characteristics, and income
- **Target**: Median house value
- **Preprocessing**: StandardScaler for feature normalization, LabelEncoder for categorical variables

## 📝 Features Used

1. **Location**: Longitude, Latitude
2. **Housing**: Median age, Total rooms, Total bedrooms
3. **Demographics**: Population, Households
4. **Economic**: Median income
5. **Categorical**: Ocean proximity

## 🎨 Tech Stack

- **Backend**: FastAPI, scikit-learn (MLPRegressor)
- **Frontend**: Streamlit
- **Data Processing**: Pandas, NumPy
- **API**: RESTful

## 📄 License

MIT License
