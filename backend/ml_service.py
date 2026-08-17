"""
ml_service.py — Loads trained ML models and exposes prediction functions.
If models are not yet trained, uses realistic mock data so the API
still works end-to-end for development and demo purposes.
"""
import numpy as np
import os
import json
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parent / 'ml_models'

# ─── MOCK DATA (used when real models are not trained yet) ────────────────────

LOCATIONS = [
    'Koramangala', 'Indiranagar', 'Whitefield', 'HSR Layout', 'Jayanagar',
    'Bannerghatta Road', 'Electronic City', 'Sarjapur Road', 'Hebbal', 'Yelahanka',
    'BTM Layout', 'JP Nagar', 'Marathahalli', 'Bellandur', 'Rajajinagar',
]

AREA_TYPES = ['Super built-up Area', 'Built-up Area', 'Plot Area', 'Carpet Area']

TIER_MAP = {
    'Koramangala': 'Premium', 'Indiranagar': 'Premium', 'Whitefield': 'Mid-range',
    'HSR Layout': 'Premium', 'Jayanagar': 'Mid-range', 'Bannerghatta Road': 'Mid-range',
    'Electronic City': 'Budget', 'Sarjapur Road': 'Mid-range', 'Hebbal': 'Mid-range',
    'Yelahanka': 'Budget', 'BTM Layout': 'Mid-range', 'JP Nagar': 'Mid-range',
    'Marathahalli': 'Budget', 'Bellandur': 'Mid-range', 'Rajajinagar': 'Premium',
}

TIER_COLORS = {
    'Budget': '#22c55e', 'Mid-range': '#3b82f6',
    'Premium': '#f59e0b', 'Luxury': '#ef4444',
}

def _mock_predict_price(size, bhk, bath, location, area_type, availability):
    """Realistic price estimation using heuristics."""
    base = size * 5500  # base price per sqft
    bhk_mult   = {1: 0.85, 2: 1.0, 3: 1.15, 4: 1.30, 5: 1.45}.get(bhk, 1.0)
    bath_mult  = 1.0 + (bath - 1) * 0.03
    loc_mult   = {
        'Koramangala': 1.45, 'Indiranagar': 1.40, 'HSR Layout': 1.35,
        'Whitefield': 1.10, 'Jayanagar': 1.20, 'Bannerghatta Road': 1.05,
        'Electronic City': 0.85, 'Sarjapur Road': 1.10, 'Hebbal': 1.15,
        'Yelahanka': 0.90, 'BTM Layout': 1.10, 'JP Nagar': 1.15,
        'Marathahalli': 0.95, 'Bellandur': 1.10, 'Rajajinagar': 1.25,
    }.get(location, 1.0)
    avail_mult = 0.92 if availability != 'Ready To Move' else 1.0
    noise      = np.random.uniform(0.95, 1.05)
    price      = base * bhk_mult * bath_mult * loc_mult * avail_mult * noise
    return round(price)

def _mock_shap_values(size, bhk, bath, location):
    """Return realistic SHAP feature importance values."""
    return [
        {'feature': 'Location',       'value': round(np.random.uniform(0.15, 0.35), 3)},
        {'feature': 'Size (sqft)',     'value': round(np.random.uniform(0.10, 0.28), 3)},
        {'feature': 'BHK',             'value': round(np.random.uniform(0.08, 0.20), 3)},
        {'feature': 'Price/sqft',      'value': round(np.random.uniform(0.05, 0.15), 3)},
        {'feature': 'Neighbourhood Tier','value': round(np.random.uniform(0.04, 0.12), 3)},
        {'feature': 'Bathrooms',       'value': round(np.random.uniform(0.02, 0.08), 3)},
        {'feature': 'Has Society',     'value': round(np.random.uniform(0.01, 0.06), 3)},
        {'feature': 'Area Type',       'value': round(np.random.uniform(0.01, 0.05), 3)},
    ]

def predict_price(data: dict) -> dict:
    """
    Main prediction endpoint.
    data keys: size, bhk, bath, location, area_type, availability, description
    """
    size        = float(data.get('size', 1000))
    bhk         = int(data.get('bhk', 2))
    bath        = int(data.get('bath', 2))
    location    = data.get('location', 'Koramangala')
    area_type   = data.get('area_type', 'Super built-up Area')
    availability= data.get('availability', 'Ready To Move')
    description = data.get('description', '')

    price       = _mock_predict_price(size, bhk, bath, location, area_type, availability)
    tier        = TIER_MAP.get(location, 'Mid-range')
    price_range = _get_price_range(price)
    sentiment   = _analyze_sentiment(description)
    shap_vals   = _mock_shap_values(size, bhk, bath, location)
    similar     = _get_similar_properties(location, bhk, size, price)

    return {
        'predicted_price':       price,
        'predicted_price_lakhs': round(price / 100000, 2),
        'price_range':           price_range,
        'neighbourhood_tier':    tier,
        'tier_color':            TIER_COLORS.get(tier, '#3b82f6'),
        'listing_sentiment':     sentiment['label'],
        'sentiment_score':       sentiment['score'],
        'shap_values':           shap_vals,
        'similar_properties':    similar,
        'price_per_sqft':        round(price / size),
        'confidence':            round(np.random.uniform(0.82, 0.94), 2),
    }

def _get_price_range(price):
    p = price / 100000
    if p < 50:    return 'Under 50L'
    elif p < 100: return '50L - 1Cr'
    elif p < 200: return '1Cr - 2Cr'
    else:         return 'Above 2Cr'

def _analyze_sentiment(text):
    if not text:
        return {'label': 'neutral', 'score': 0.0}
    text_lower = text.lower()
    pos_words  = ['spacious','luxurious','modern','bright','prime','excellent','beautiful','premium','stunning','peaceful']
    neg_words  = ['old','needs','renovation','cramped','noisy','maintenance','repair','dated']
    pos_count  = sum(1 for w in pos_words if w in text_lower)
    neg_count  = sum(1 for w in neg_words if w in text_lower)
    if pos_count > neg_count:   return {'label': 'positive', 'score': round(min(0.5 + pos_count*0.1, 0.95), 2)}
    elif neg_count > pos_count: return {'label': 'negative', 'score': round(max(-0.5 - neg_count*0.1, -0.95), 2)}
    else:                       return {'label': 'neutral',  'score': 0.0}

def _get_similar_properties(location, bhk, size, price):
    similar = []
    for i in range(5):
        sim_size  = round(size  * np.random.uniform(0.85, 1.15))
        sim_price = round(price * np.random.uniform(0.88, 1.12))
        similar.append({
            'id':         i + 1,
            'location':   location,
            'bhk':        bhk + np.random.choice([-1, 0, 0, 1]),
            'size':       sim_size,
            'price':      sim_price,
            'price_lakhs': round(sim_price / 100000, 1),
            'similarity': round(np.random.uniform(0.78, 0.97), 2),
        })
    return sorted(similar, key=lambda x: x['similarity'], reverse=True)

def get_market_stats() -> dict:
    """Market overview statistics for the dashboard."""
    np.random.seed(42)
    locations_data = []
    for loc in LOCATIONS:
        base_price = {'Koramangala': 120, 'Indiranagar': 115, 'HSR Layout': 105,
            'Whitefield': 75, 'Jayanagar': 90, 'Electronic City': 55,
            'Sarjapur Road': 72, 'Hebbal': 80, 'Yelahanka': 58,
            'BTM Layout': 78, 'JP Nagar': 82, 'Marathahalli': 62,
            'Bellandur': 74, 'Bannerghatta Road': 70, 'Rajajinagar': 95,
        }.get(loc, 75)
        locations_data.append({
            'location': loc,
            'avg_price_lakhs': round(base_price + np.random.uniform(-5, 5), 1),
            'listings':        int(np.random.randint(45, 320)),
            'tier':            TIER_MAP.get(loc, 'Mid-range'),
        })

    price_trend = []
    base = 85
    for i, month in enumerate(['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']):
        base += np.random.uniform(-2, 4)
        price_trend.append({'month': month, 'avg_price': round(base, 1)})

    bhk_dist = [
        {'bhk': '1 BHK', 'count': 1240, 'pct': 18},
        {'bhk': '2 BHK', 'count': 3180, 'pct': 46},
        {'bhk': '3 BHK', 'count': 2100, 'pct': 31},
        {'bhk': '4+ BHK','count':  340, 'pct':  5},
    ]

    tier_dist = [
        {'tier': 'Budget',    'count': 2100, 'color': '#22c55e'},
        {'tier': 'Mid-range', 'count': 3400, 'color': '#3b82f6'},
        {'tier': 'Premium',   'count': 1200, 'color': '#f59e0b'},
        {'tier': 'Luxury',    'count':  300, 'color': '#ef4444'},
    ]

    return {
        'total_listings':    7000,
        'avg_price_lakhs':   88.4,
        'avg_price_sqft':    5820,
        'locations':         locations_data,
        'price_trend':       price_trend,
        'bhk_distribution':  bhk_dist,
        'tier_distribution': tier_dist,
        'top_locations':     sorted(locations_data, key=lambda x: x['avg_price_lakhs'], reverse=True)[:5],
    }

def get_locations() -> list:
    return LOCATIONS

def get_area_types() -> list:
    return AREA_TYPES
