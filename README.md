# 🏠 PropIntel — Real Estate Price Intelligence Platform

Full-stack ML web application: Django REST API backend + React dashboard frontend.

## Project Structure

```
propintel/
├── backend/                    # Django REST API
│   ├── propintel/              # Django project settings
│   │   ├── settings.py
│   │   ├── urls.py
│   │   └── wsgi.py
│   ├── api/                    # DRF app
│   │   ├── models.py           # PredictionLog model
│   │   ├── serializers.py      # Request/Response serializers
│   │   ├── views.py            # 5 API endpoints
│   │   └── urls.py             # URL routing
│   ├── ml_service.py           # ML prediction engine
│   ├── ml_models/              # Trained model files (.pkl)
│   ├── manage.py
│   └── requirements.txt
│
└── frontend/                   # React + Vite
    ├── src/
    │   ├── App.jsx             # Complete dashboard (all pages)
    │   ├── main.jsx            # Entry point
    │   └── utils/api.js        # API service layer
    ├── index.html
    ├── package.json
    └── vite.config.js
```

---

## API Endpoints

| Method | Endpoint              | Description                          |
|--------|-----------------------|--------------------------------------|
| POST   | /api/predict/         | Predict price for a property         |
| GET    | /api/market-stats/    | Market overview, trends, distribution|
| GET    | /api/locations/       | Available locations and area types   |
| GET    | /api/history/         | Last 20 predictions (from DB)        |
| GET    | /api/health/          | Health check                         |

### POST /api/predict/ — Request Body
```json
{
  "size": 1200,
  "bhk": 2,
  "bath": 2,
  "location": "Koramangala",
  "area_type": "Super built-up Area",
  "availability": "Ready To Move",
  "description": "Spacious modern flat with great amenities"
}
```

### POST /api/predict/ — Response
```json
{
  "predicted_price": 9500000,
  "predicted_price_lakhs": 95.0,
  "price_range": "50L - 1Cr",
  "neighbourhood_tier": "Premium",
  "tier_color": "#f59e0b",
  "listing_sentiment": "positive",
  "sentiment_score": 0.75,
  "price_per_sqft": 7916,
  "confidence": 0.91,
  "shap_values": [...],
  "similar_properties": [...]
}
```

---

## Setup Instructions

### Step 1 — Backend Setup

```bash
# Go to backend folder
cd propintel/backend

# Create virtual environment
python -m venv venv

# Activate it
# On Windows:
venv\Scripts\activate
# On Mac/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run migrations
python manage.py makemigrations
python manage.py migrate

# Create superuser (optional, for admin panel)
python manage.py createsuperuser

# Start Django server
python manage.py runserver
# Server runs at: http://localhost:8000
```

### Step 2 — Frontend Setup

```bash
# Open a NEW terminal
cd propintel/frontend

# Install dependencies
npm install

# Start React dev server
npm run dev
# App runs at: http://localhost:3000
```

### Step 3 — Open the App

Open your browser at: **http://localhost:3000**

---

## Frontend Pages

| Page        | Route      | Description                                     |
|-------------|------------|-------------------------------------------------|
| Dashboard   | /dashboard | KPI cards, price trend, BHK & tier distribution |
| Predictor   | /predict   | Property form → predicted price + SHAP chart    |
| Market      | /market    | All-location price comparison bar chart          |
| History     | /history   | Table of all previous predictions from DB        |

---

## Adding Real ML Models

Once you have trained your models (see the Step-by-Step Guide), replace the
mock predictions in `ml_service.py` with real model calls:

```python
import joblib
import numpy as np

# Load trained models
xgb_model  = joblib.load(MODELS_DIR / 'xgb_price.pkl')
scaler     = joblib.load(MODELS_DIR / 'scaler.pkl')
pca_model  = joblib.load(MODELS_DIR / 'pca.pkl')
km_model   = joblib.load(MODELS_DIR / 'kmeans.pkl')
mlp_clf    = joblib.load(MODELS_DIR / 'mlp_classifier.pkl')

def predict_price(data):
    # Build feature vector
    features = build_features(data)
    scaled   = scaler.transform([features])
    pca_feat = pca_model.transform(scaled)
    
    # XGBoost regression
    log_pred = xgb_model.predict(pca_feat)[0]
    price    = np.expm1(log_pred)
    
    # SHAP values
    import shap
    explainer   = shap.TreeExplainer(xgb_model)
    shap_values = explainer.shap_values(pca_feat)
    
    return { 'predicted_price': round(price), ... }
```

---

## Tech Stack

| Layer     | Technology                          |
|-----------|-------------------------------------|
| Backend   | Python 3.11, Django 4.2, DRF 3.14  |
| Database  | SQLite (dev) / PostgreSQL (prod)    |
| ML Engine | scikit-learn, XGBoost, SHAP, numpy  |
| Frontend  | React 18, Vite 5, Recharts 2.10     |
| Styling   | Pure CSS-in-JS (no external UI lib) |
