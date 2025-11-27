import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import xgboost as xgb
import pickle
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("SANTANDER PRODUCT RECOMMENDATION - ML MODEL")
print("=" * 80)

# Product columns
product_cols = [
    'ind_ahor_fin_ult1', 'ind_aval_fin_ult1', 'ind_cco_fin_ult1', 'ind_cder_fin_ult1',
    'ind_cno_fin_ult1', 'ind_ctju_fin_ult1', 'ind_ctma_fin_ult1', 'ind_ctop_fin_ult1',
    'ind_ctpp_fin_ult1', 'ind_deco_fin_ult1', 'ind_deme_fin_ult1', 'ind_dela_fin_ult1',
    'ind_ecue_fin_ult1', 'ind_fond_fin_ult1', 'ind_hip_fin_ult1', 'ind_plan_fin_ult1',
    'ind_pres_fin_ult1', 'ind_reca_fin_ult1', 'ind_tjcr_fin_ult1', 'ind_valo_fin_ult1',
    'ind_viv_fin_ult1', 'ind_nomina_ult1', 'ind_nom_pens_ult1', 'ind_recibo_ult1'
]

def prepare_features(df):
    """Prepare features from raw data"""
    df = df.copy()

    # Convert product columns to numeric
    for col in product_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype(int)

    # Clean demographic features
    df['age'] = pd.to_numeric(df['age'], errors='coerce')
    df['age'] = df['age'].fillna(df['age'].median()).clip(18, 100)

    df['antiguedad'] = pd.to_numeric(df['antiguedad'], errors='coerce')
    df['antiguedad'] = df['antiguedad'].fillna(0).clip(0, 1000)

    df['renta'] = pd.to_numeric(df['renta'], errors='coerce')
    df['renta'] = df['renta'].fillna(df['renta'].median())

    df['ind_nuevo'] = pd.to_numeric(df['ind_nuevo'], errors='coerce').fillna(0).astype(int)
    df['ind_actividad_cliente'] = pd.to_numeric(df['ind_actividad_cliente'], errors='coerce').fillna(0).astype(int)

    # Encode categorical features
    df['sexo'] = df['sexo'].map({'H': 1, 'V': 0}).fillna(0).astype(int)

    # Province code
    df['cod_prov'] = pd.to_numeric(df['cod_prov'], errors='coerce').fillna(0).astype(int)

    # Segment
    segment_map = {'01 - TOP': 3, '02 - PARTICULARES': 2, '03 - UNIVERSITARIO': 1}
    df['segmento_encoded'] = df['segmento'].map(segment_map).fillna(0).astype(int)

    # Feature: total products owned
    df['total_products'] = df[product_cols].sum(axis=1)

    return df

print("\n[1/5] Loading and preparing data...")

# Load training data - use last few months
print("   Loading training data...")
train = pd.read_csv('santander-product-recommendation/train_ver2.csv',
                    dtype={'ncodpers': int})

# Get available dates
dates = sorted(train['fecha_dato'].unique())
print(f"   Available dates: {len(dates)} months from {dates[0]} to {dates[-1]}")

# Use multiple months for training
# Month T-2 -> T-1 as one training example
# Month T-1 -> T as another training example
training_pairs = [
    (dates[-4], dates[-3]),  # 2016-02 -> 2016-03
    (dates[-3], dates[-2]),  # 2016-03 -> 2016-04
    (dates[-2], dates[-1]),  # 2016-04 -> 2016-05
]

print(f"\n   Creating training data from {len(training_pairs)} month pairs...")

all_training_data = []

for month_t, month_t1 in training_pairs:
    print(f"   Processing {month_t} -> {month_t1}")

    data_t = train[train['fecha_dato'] == month_t].copy()
    data_t1 = train[train['fecha_dato'] == month_t1].copy()

    # Keep only customers in both months
    merged = data_t.merge(data_t1[['ncodpers'] + product_cols],
                          on='ncodpers', suffixes=('', '_next'))

    print(f"      Customers: {len(merged)}")
    all_training_data.append(merged)

# Combine all training data
train_data = pd.concat(all_training_data, ignore_index=True)
print(f"\n   Total training samples: {len(train_data)}")

print("\n[2/5] Feature engineering...")
train_data = prepare_features(train_data)

# Define feature columns
feature_cols = (
    product_cols +  # Current product ownership (24 features)
    ['age', 'antiguedad', 'renta', 'ind_nuevo', 'ind_actividad_cliente',
     'sexo', 'cod_prov', 'segmento_encoded', 'total_products']
)

X = train_data[feature_cols].values
print(f"   Feature matrix shape: {X.shape}")

# Create target labels for each product (new additions)
print("\n[3/5] Creating target labels (new product additions)...")
targets = {}
for product in product_cols:
    product_next = product + '_next'
    # Target = 1 if customer didn't have product but will have it next month
    current = train_data[product].values
    next_month = pd.to_numeric(train_data[product_next], errors='coerce').fillna(0).astype(int).values

    targets[product] = ((current == 0) & (next_month == 1)).astype(int)

    pos_count = targets[product].sum()
    pos_rate = pos_count / len(targets[product]) * 100
    print(f"   {product:25s}: {pos_count:6d} positives ({pos_rate:5.3f}%)")

print("\n[4/5] Training XGBoost models (one per product)...")
print("   This may take a few minutes...")

models = {}
trained_count = 0

# Focus on top products that are actually being added
top_products = [
    'ind_recibo_ult1', 'ind_nom_pens_ult1', 'ind_nomina_ult1', 'ind_tjcr_fin_ult1',
    'ind_cco_fin_ult1', 'ind_ecue_fin_ult1', 'ind_cno_fin_ult1', 'ind_reca_fin_ult1',
    'ind_ctop_fin_ult1', 'ind_ctma_fin_ult1', 'ind_ctpp_fin_ult1', 'ind_ahor_fin_ult1'
]

for product in top_products:
    y = targets[product]

    # Skip if too few positives
    if y.sum() < 10:
        print(f"   Skipping {product} (too few positives)")
        continue

    # Calculate scale_pos_weight for imbalanced data
    neg_count = len(y) - y.sum()
    pos_count = y.sum()
    scale_pos_weight = neg_count / max(pos_count, 1)

    # Train XGBoost model with reduced complexity for speed
    model = xgb.XGBClassifier(
        max_depth=5,
        learning_rate=0.1,
        n_estimators=50,  # Reduced for faster training
        objective='binary:logistic',
        scale_pos_weight=scale_pos_weight,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        eval_metric='logloss'
    )

    model.fit(X, y, verbose=False)
    models[product] = model
    trained_count += 1
    print(f"   [{trained_count}/{len(top_products)}] Trained {product}")

print(f"\n   Successfully trained {len(models)} models")

# Save models
print("\n[5/5] Saving models...")
with open('models.pkl', 'wb') as f:
    pickle.dump({
        'models': models,
        'feature_cols': feature_cols,
        'product_cols': product_cols,
        'top_products': top_products
    }, f)

print("   Models saved to: models.pkl")

print("\n" + "=" * 80)
print("TRAINING COMPLETE!")
print("=" * 80)
print(f"Trained {len(models)} XGBoost models")
print("Next step: Run prediction script to generate submission")
print("=" * 80)
