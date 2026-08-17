"""
train_models.py
===============
Run this script ONCE to train all PropIntel ML models and save them
as .pkl files inside the ml_models/ folder.

Usage:
    cd backend/
    python train_models.py

After this runs, ml_models/ will contain:
    xgb_price.pkl        — XGBoost price regressor
    scaler.pkl           — RobustScaler
    pca.pkl              — PCA for location features
    kmeans.pkl           — K-Means neighbourhood clustering
    mlp_classifier.pkl   — MLP price range classifier
    tfidf.pkl            — TF-IDF vectoriser for listing descriptions
    feature_names.pkl    — List of feature names (needed at inference time)
    metadata.pkl         — Tier names, label encoders, etc.
"""

import os, sys, warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import joblib
from pathlib import Path

# ── scikit-learn ──────────────────────────────────────────────────────────────
from sklearn.model_selection import train_test_split, KFold, GridSearchCV
from sklearn.preprocessing   import RobustScaler, OneHotEncoder, LabelEncoder
from sklearn.impute           import SimpleImputer
from sklearn.decomposition    import PCA
from sklearn.cluster          import KMeans
from sklearn.neural_network   import MLPClassifier
from sklearn.metrics          import (mean_squared_error, r2_score,
                                       mean_absolute_error, classification_report,
                                       silhouette_score)
from sklearn.feature_extraction.text import TfidfVectorizer

import xgboost as xgb

# ── paths ─────────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / 'ml_models'
DATA_PATH  = BASE_DIR / 'data' / 'Bengaluru_House_Data.csv'
MODELS_DIR.mkdir(exist_ok=True)
(BASE_DIR / 'data').mkdir(exist_ok=True)

print("=" * 60)
print("  PropIntel — ML Model Training Pipeline")
print("=" * 60)

# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 — LOAD DATA
# ══════════════════════════════════════════════════════════════════════════════
print("\n[1/12] Loading dataset...")

if not DATA_PATH.exists():
    print("  Dataset not found. Downloading from GitHub mirror...")
    url = ("https://raw.githubusercontent.com/"
           "dsrscientist/dataset1/master/Bengaluru_House_Data.csv")
    try:
        df = pd.read_csv(url)
        df.to_csv(DATA_PATH, index=False)
        print(f"  Downloaded and saved to {DATA_PATH}")
    except Exception as e:
        print(f"\n  ERROR: Could not download dataset: {e}")
        print("  Please download manually from:")
        print("  https://www.kaggle.com/datasets/amitabhajoy/bengaluru-house-price-data")
        print("  and place it at: backend/data/Bengaluru_House_Data.csv")
        sys.exit(1)
else:
    df = pd.read_csv(DATA_PATH)

print(f"  Loaded: {df.shape[0]:,} rows × {df.shape[1]} columns")
print(f"  Columns: {list(df.columns)}")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 — FIX total_sqft
# ══════════════════════════════════════════════════════════════════════════════
print("\n[2/12] Fixing total_sqft column...")

def convert_sqft(x):
    """Convert messy sqft text to float.
    Handles: plain numbers, ranges '1000-1200', unit variants 'Sq. Meter'.
    """
    tokens = str(x).split('-')
    if len(tokens) == 2:
        try:
            return (float(tokens[0]) + float(tokens[1])) / 2
        except:
            return None
    if 'Sq. Meter' in str(x):
        try:
            return float(str(x).replace('Sq. Meter', '').strip()) * 10.764
        except:
            return None
    try:
        return float(x)
    except:
        return None

df['total_sqft_clean'] = df['total_sqft'].apply(convert_sqft)
before = len(df)
df = df.dropna(subset=['total_sqft_clean', 'price'])
print(f"  Rows after sqft fix + drop nulls: {len(df):,} (removed {before-len(df)})")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 — EXTRACT BHK
# ══════════════════════════════════════════════════════════════════════════════
print("\n[3/12] Extracting BHK from size column...")

df['bhk'] = df['size'].apply(
    lambda x: int(str(x).split(' ')[0]) if pd.notna(x) else 0
)
df = df[df['bhk'].between(1, 10)]
print(f"  BHK distribution:\n{df['bhk'].value_counts().head()}")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 4 — HANDLE MISSING VALUES
# ══════════════════════════════════════════════════════════════════════════════
print("\n[4/12] Handling missing values...")
print(f"  Missing before:\n{df.isnull().sum()[df.isnull().sum()>0]}")

df['bath']        = df['bath'].fillna(df['bath'].median())
df['balcony']     = df['balcony'].fillna(df['balcony'].median())
df['has_society'] = df['society'].notna().astype(int)
df = df.drop(columns=['society', 'size', 'total_sqft'], errors='ignore')

print(f"  Missing after: {df.isnull().sum().sum()} (should be 0)")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 5 — REMOVE OUTLIERS
# ══════════════════════════════════════════════════════════════════════════════
print("\n[5/12] Removing outliers...")
before = len(df)

# Physical constraint: at least 300 sqft per BHK
df = df[df['total_sqft_clean'] >= (df['bhk'] * 300)]

# Price percentile filter
q_low, q_high = df['price'].quantile(0.01), df['price'].quantile(0.99)
df = df[(df['price'] >= q_low) & (df['price'] <= q_high)]

# Price per sqft outliers within each location
df['price_per_sqft'] = df['price'] * 100000 / df['total_sqft_clean']
cleaned = []
for loc, sub in df.groupby('location'):
    m, s = sub['price_per_sqft'].mean(), sub['price_per_sqft'].std()
    cleaned.append(sub[(sub['price_per_sqft'] > m-s) & (sub['price_per_sqft'] < m+s)])
df = pd.concat(cleaned, ignore_index=True)

print(f"  Rows removed: {before - len(df):,} | Remaining: {len(df):,}")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 6 — REDUCE LOCATION CARDINALITY
# ══════════════════════════════════════════════════════════════════════════════
print("\n[6/12] Reducing location cardinality...")
before_locs = df['location'].nunique()
loc_counts  = df['location'].value_counts()
df['location'] = df['location'].apply(
    lambda x: 'other' if loc_counts.get(x, 0) < 10 else x
)
print(f"  Locations: {before_locs} → {df['location'].nunique()} unique")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 7 — FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════════════════════
print("\n[7/12] Engineering features...")

df['log_price']      = np.log1p(df['price'])
df['log_sqft']       = np.log1p(df['total_sqft_clean'])
df['is_ready']       = (df['availability'] == 'Ready To Move').astype(int)
df['bhk_bath_ratio'] = df['bath'] / df['bhk'].replace(0, 1)
df['location_freq']  = df['location'].map(df['location'].value_counts() / len(df))

print(f"  New features: log_price, log_sqft, is_ready, bhk_bath_ratio, location_freq")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 8 — TARGET ENCODE LOCATION (K-Fold to prevent leakage)
# ══════════════════════════════════════════════════════════════════════════════
print("\n[8/12] K-Fold target encoding for location...")

df = df.reset_index(drop=True)
df['loc_price_encode'] = 0.0
global_mean = df['log_price'].mean()
kf = KFold(n_splits=5, shuffle=True, random_state=42)

for tr_idx, val_idx in kf.split(df):
    loc_median = df.iloc[tr_idx].groupby('location')['log_price'].median()
    df.loc[val_idx, 'loc_price_encode'] = (
        df.loc[val_idx, 'location']
        .map(loc_median)
        .fillna(global_mean)
        .values
    )

# Save location->median mapping for inference
LOC_PRICE_MAP = df.groupby('location')['log_price'].median().to_dict()
print(f"  Location encoding range: {df['loc_price_encode'].min():.2f} – {df['loc_price_encode'].max():.2f}")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 9 — ENCODE CATEGORICAL COLUMNS
# ══════════════════════════════════════════════════════════════════════════════
print("\n[9/12] Encoding categorical columns...")

ohe = OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore')
area_enc  = ohe.fit_transform(df[['area_type']])
area_cols = ohe.get_feature_names_out(['area_type'])
df = pd.concat([df, pd.DataFrame(area_enc, columns=area_cols, index=df.index)], axis=1)
df['bath']    = df['bath'].astype(int)
df['balcony'] = df['balcony'].astype(int)

print(f"  area_type encoded into: {list(area_cols)}")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 10 — TRAIN / VAL / TEST SPLIT
# ══════════════════════════════════════════════════════════════════════════════
print("\n[10/12] Splitting data...")

FEATURES = (
    ['log_sqft', 'bhk', 'bath', 'balcony', 'is_ready', 'has_society',
     'location_freq', 'loc_price_encode', 'bhk_bath_ratio', 'price_per_sqft']
    + list(area_cols)
)
TARGET = 'log_price'

X = df[FEATURES].values
y = df[TARGET].values

X_tr,  X_tmp, y_tr,  y_tmp = train_test_split(X, y, test_size=0.30, random_state=42)
X_val, X_te,  y_val, y_te  = train_test_split(X_tmp, y_tmp, test_size=0.50, random_state=42)

print(f"  Train: {len(X_tr):,} | Val: {len(X_val):,} | Test: {len(X_te):,}")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 11 — SCALE + PCA
# ══════════════════════════════════════════════════════════════════════════════
print("\n[11/12] Scaling and PCA...")

scaler = RobustScaler()
X_tr_s  = scaler.fit_transform(X_tr)
X_val_s = scaler.transform(X_val)
X_te_s  = scaler.transform(X_te)
joblib.dump(scaler, MODELS_DIR / 'scaler.pkl')
print("  ✓ scaler.pkl saved")

# PCA on location-related features
loc_idx = [FEATURES.index(f) for f in
           ['location_freq', 'loc_price_encode', 'price_per_sqft'] + list(area_cols)]
pca = PCA(n_components=0.95, random_state=42)
X_pca_tr  = pca.fit_transform(X_tr_s[:, loc_idx])
X_pca_val = pca.transform(X_val_s[:, loc_idx])
X_pca_te  = pca.transform(X_te_s[:, loc_idx])
joblib.dump(pca, MODELS_DIR / 'pca.pkl')
print(f"  ✓ pca.pkl saved ({pca.n_components_} components, "
      f"{sum(pca.explained_variance_ratio_)*100:.1f}% variance)")

# Build final feature matrix: non-location features + PCA components
non_loc_idx = [i for i in range(len(FEATURES)) if i not in loc_idx]
X_final_tr  = np.hstack([X_tr_s[:,  non_loc_idx], X_pca_tr])
X_final_val = np.hstack([X_val_s[:, non_loc_idx], X_pca_val])
X_final_te  = np.hstack([X_te_s[:,  non_loc_idx], X_pca_te])


# ══════════════════════════════════════════════════════════════════════════════
# MODEL 1 — XGBOOST PRICE REGRESSOR
# ══════════════════════════════════════════════════════════════════════════════
print("\n[12/12] Training models...")
print("\n  [Model 1/4] XGBoost Price Regressor...")

xgb_model = xgb.XGBRegressor(
    n_estimators    = 400,
    max_depth       = 6,
    learning_rate   = 0.05,
    subsample       = 0.8,
    colsample_bytree= 0.8,
    random_state    = 42,
    objective       = 'reg:squarederror',
    early_stopping_rounds = 20,
    eval_metric     = 'rmse',
    verbosity       = 0,
)
xgb_model.fit(
    X_final_tr, y_tr,
    eval_set=[(X_final_val, y_val)],
    verbose=False,
)

y_pred_log = xgb_model.predict(X_final_te)
y_pred     = np.expm1(y_pred_log)
y_true     = np.expm1(y_te)
rmse = np.sqrt(mean_squared_error(y_true, y_pred))
mae  = mean_absolute_error(y_true, y_pred)
r2   = r2_score(y_true, y_pred)
print(f"  XGBoost Results:")
print(f"    RMSE : ₹{rmse/100000:.2f} Lakhs")
print(f"    MAE  : ₹{mae/100000:.2f} Lakhs")
print(f"    R²   : {r2:.4f}")

joblib.dump(xgb_model, MODELS_DIR / 'xgb_price.pkl')
print("  ✓ xgb_price.pkl saved")


# ══════════════════════════════════════════════════════════════════════════════
# MODEL 2 — K-MEANS NEIGHBOURHOOD CLUSTERING
# ══════════════════════════════════════════════════════════════════════════════
print("\n  [Model 2/4] K-Means Neighbourhood Clustering...")

# Use PCA features for clustering (location features only)
sil_scores = {}
for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=20, random_state=42)
    labels = km.fit_predict(X_pca_tr)
    sil_scores[k] = silhouette_score(X_pca_tr, labels)

best_k = max(sil_scores, key=sil_scores.get)
print(f"  Silhouette scores: {sil_scores}")
print(f"  Best K = {best_k} (silhouette = {sil_scores[best_k]:.3f})")

km_final = KMeans(n_clusters=best_k, n_init=20, random_state=42)
km_final.fit(X_pca_tr)

# Assign tier names by median price per cluster
df_temp = df.iloc[:len(X_tr)].copy()
df_temp['cluster'] = km_final.labels_
tier_prices = df_temp.groupby('cluster')['price'].median().sort_values()
TIER_NAMES  = {int(c): name for c, name in
               zip(tier_prices.index, ['Budget', 'Mid-range', 'Premium', 'Luxury'][:best_k])}
print(f"  Tier mapping: {TIER_NAMES}")

joblib.dump(km_final, MODELS_DIR / 'kmeans.pkl')
print("  ✓ kmeans.pkl saved")


# ══════════════════════════════════════════════════════════════════════════════
# MODEL 3 — MLP PRICE RANGE CLASSIFIER
# ══════════════════════════════════════════════════════════════════════════════
print("\n  [Model 3/4] MLP Price Range Classifier...")

PRICE_RANGE_NAMES = {0:'Under 50L', 1:'50L-1Cr', 2:'1Cr-2Cr', 3:'Above 2Cr'}

# ── FIX: create price buckets from the FULL dataset BEFORE splitting ──────────
# This ensures all 4 classes appear in every split.
# Using df['price'] directly (in lakhs already) — no expm1 needed here.
price_in_lakhs = df['price']  # already in lakhs in this dataset
bins = [0, 50, 100, 200, float('inf')]
labels_pr = [0, 1, 2, 3]

df['price_range'] = pd.cut(
    price_in_lakhs,
    bins=bins,
    labels=labels_pr,
    include_lowest=True
).astype(int)

print(f"  Price range distribution (full dataset):")
print(df['price_range'].value_counts().sort_index()
      .rename({v:k for k,v in PRICE_RANGE_NAMES.items()}))

# ── Split price_range labels using SAME indices as X split ───────────────────
y_range_all = df['price_range'].values

# Re-create the same indices used for X_tr / X_val / X_te
# We need to split y_range_all with the SAME random_state=42 splits
n = len(X)
idx_all = np.arange(n)
idx_tr, idx_tmp = train_test_split(idx_all, test_size=0.30, random_state=42)
idx_val, idx_te = train_test_split(idx_tmp,  test_size=0.50, random_state=42)

y_range_tr  = y_range_all[idx_tr]
y_range_val = y_range_all[idx_val]
y_range_te  = y_range_all[idx_te]

print(f"  Classes in train : {sorted(np.unique(y_range_tr))}")
print(f"  Classes in test  : {sorted(np.unique(y_range_te))}")

# ── Verify all 4 classes present, warn if not ────────────────────────────────
missing = set(labels_pr) - set(np.unique(y_range_te))
if missing:
    print(f"  WARNING: classes {missing} missing from test set — "
          f"classification_report will use only present classes.")

mlp = MLPClassifier(
    hidden_layer_sizes  = (256, 128, 64),
    activation          = 'relu',
    alpha               = 0.001,
    max_iter            = 500,
    random_state        = 42,
    early_stopping      = True,
    validation_fraction = 0.1,
    n_iter_no_change    = 20,
    verbose             = False,
)
mlp.fit(X_final_tr, y_range_tr)

mlp_preds       = mlp.predict(X_final_te)
present_classes = sorted(np.unique(np.concatenate([y_range_te, mlp_preds])))
present_names   = [PRICE_RANGE_NAMES[c] for c in present_classes]

print(f"  MLP Classifier Report:")
print(classification_report(
    y_range_te, mlp_preds,
    labels      = present_classes,
    target_names= present_names,
))
joblib.dump(mlp, MODELS_DIR / 'mlp_classifier.pkl')
print("  ✓ mlp_classifier.pkl saved")


# ══════════════════════════════════════════════════════════════════════════════
# MODEL 4 — TF-IDF VECTORISER FOR LISTING DESCRIPTIONS
# ══════════════════════════════════════════════════════════════════════════════
print("\n  [Model 4/4] TF-IDF Vectoriser...")

# Fit on any text column — using location names as proxy if no descriptions
# In real use, fit this on your listing description column
sample_texts = df['location'].fillna('').tolist()

tfidf = TfidfVectorizer(
    max_features = 3000,
    ngram_range  = (1, 2),
    min_df       = 3,
    sublinear_tf = True,
)
tfidf.fit(sample_texts)
joblib.dump(tfidf, MODELS_DIR / 'tfidf.pkl')
print("  ✓ tfidf.pkl saved")


# ══════════════════════════════════════════════════════════════════════════════
# SAVE METADATA — needed at inference time in ml_service.py
# ══════════════════════════════════════════════════════════════════════════════
print("\n  Saving metadata...")

metadata = {
    'feature_names'      : FEATURES,
    'area_cols'          : list(area_cols),
    'loc_idx'            : loc_idx,
    'non_loc_idx'        : non_loc_idx,
    'loc_price_map'      : LOC_PRICE_MAP,
    'global_mean_log_price': global_mean,
    'tier_names'         : TIER_NAMES,
    'price_range_names'  : PRICE_RANGE_NAMES,
    'ohe_categories'     : ohe.categories_,
    'location_freq_map'  : df['location'].value_counts().div(len(df)).to_dict(),
    'n_pca_components'   : int(pca.n_components_),
    'best_k'             : best_k,
}
joblib.dump(metadata, MODELS_DIR / 'metadata.pkl')
joblib.dump(ohe,      MODELS_DIR / 'ohe.pkl')
print("  ✓ metadata.pkl saved")
print("  ✓ ohe.pkl saved")


# ══════════════════════════════════════════════════════════════════════════════
# FINAL SUMMARY
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("  Training complete! Files saved to ml_models/:")
for f in sorted(MODELS_DIR.iterdir()):
    size_kb = f.stat().st_size / 1024
    print(f"    {f.name:<30} ({size_kb:.1f} KB)")
print("=" * 60)
print("\n  Next step: update ml_service.py to load these models.")
print("  See the updated ml_service.py in the project for how.\n")