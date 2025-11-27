import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
import pickle
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("SANTANDER - XGBOOST WITH LAG FEATURES (Based on 2nd place solution)")
print("=" * 80)
print("\nKey features:")
print("1. Product lag features (t-1, t-2, t-3 months)")
print("2. XGBoost handles class imbalance naturally")
print("3. Simple and effective - no neural network complexity")
print("=" * 80)

product_cols = [
    'ind_ahor_fin_ult1', 'ind_aval_fin_ult1', 'ind_cco_fin_ult1', 'ind_cder_fin_ult1',
    'ind_cno_fin_ult1', 'ind_ctju_fin_ult1', 'ind_ctma_fin_ult1', 'ind_ctop_fin_ult1',
    'ind_ctpp_fin_ult1', 'ind_deco_fin_ult1', 'ind_deme_fin_ult1', 'ind_dela_fin_ult1',
    'ind_ecue_fin_ult1', 'ind_fond_fin_ult1', 'ind_hip_fin_ult1', 'ind_plan_fin_ult1',
    'ind_pres_fin_ult1', 'ind_reca_fin_ult1', 'ind_tjcr_fin_ult1', 'ind_valo_fin_ult1',
    'ind_viv_fin_ult1', 'ind_nomina_ult1', 'ind_nom_pens_ult1', 'ind_recibo_ult1'
]

print("\n[1/5] Loading training data...")
train = pd.read_csv('santander-product-recommendation/train_ver2.csv',
                    dtype={'ncodpers': int})

dates = sorted(train['fecha_dato'].unique())
print(f"   Available dates: {len(dates)} months")

# Use last 4 months for training (memory efficient)
training_months = []
for i in range(len(dates) - 5, len(dates) - 1):
    t_minus3 = dates[i - 3]
    t_minus2 = dates[i - 2]
    t_minus1 = dates[i - 1]
    t = dates[i]
    t_plus1 = dates[i + 1]
    training_months.append((t_minus3, t_minus2, t_minus1, t, t_plus1))

print(f"\n   Creating training data from {len(training_months)} month pairs (memory efficient)...")

all_training_data = []
for t_minus3, t_minus2, t_minus1, t, t_plus1 in training_months:
    print(f"   Processing {t} -> {t_plus1}")

    # Load time points
    data_t_minus3 = train[train['fecha_dato'] == t_minus3][['ncodpers'] + product_cols].copy()
    data_t_minus2 = train[train['fecha_dato'] == t_minus2][['ncodpers'] + product_cols].copy()
    data_t_minus1 = train[train['fecha_dato'] == t_minus1][['ncodpers'] + product_cols].copy()
    data_t = train[train['fecha_dato'] == t].copy()
    data_t_plus1 = train[train['fecha_dato'] == t_plus1][['ncodpers'] + product_cols].copy()

    # Merge with lags
    merged = data_t.merge(data_t_minus1, on='ncodpers', how='left', suffixes=('', '_lag1'))
    merged = merged.merge(data_t_minus2, on='ncodpers', how='left', suffixes=('', '_lag2'))
    merged = merged.merge(data_t_minus3, on='ncodpers', how='left', suffixes=('', '_lag3'))
    merged = merged.merge(data_t_plus1[['ncodpers'] + product_cols], on='ncodpers',
                         how='left', suffixes=('', '_next'))

    all_training_data.append(merged)

train_data = pd.concat(all_training_data, ignore_index=True)
print(f"\n   Total training samples: {len(train_data):,}")

print("\n[2/5] Feature engineering...")

# Convert products to numeric
for col in product_cols:
    train_data[col] = pd.to_numeric(train_data[col], errors='coerce').fillna(0).astype(int)
    for lag in ['_lag1', '_lag2', '_lag3', '_next']:
        lag_col = col + lag
        if lag_col in train_data.columns:
            train_data[lag_col] = pd.to_numeric(train_data[lag_col], errors='coerce').fillna(0).astype(int)

# Demographics
train_data['age'] = pd.to_numeric(train_data['age'], errors='coerce').fillna(40).clip(18, 100)
train_data['antiguedad'] = pd.to_numeric(train_data['antiguedad'], errors='coerce').fillna(0).clip(0, 1000)
train_data['renta'] = pd.to_numeric(train_data['renta'], errors='coerce').fillna(101850)
train_data['ind_nuevo'] = pd.to_numeric(train_data['ind_nuevo'], errors='coerce').fillna(0).astype(int)
train_data['ind_actividad_cliente'] = pd.to_numeric(train_data['ind_actividad_cliente'], errors='coerce').fillna(0).astype(int)
train_data['sexo'] = train_data['sexo'].map({'H': 1, 'V': 0}).fillna(0).astype(int)
train_data['cod_prov'] = pd.to_numeric(train_data['cod_prov'], errors='coerce').fillna(0).astype(int)

segment_map = {'01 - TOP': 3, '02 - PARTICULARES': 2, '03 - UNIVERSITARIO': 1}
train_data['segmento'] = train_data['segmento'].map(segment_map).fillna(0).astype(int)

# Total products at each lag
train_data['total_products'] = train_data[product_cols].sum(axis=1)
lag1_products = [c + '_lag1' for c in product_cols if c + '_lag1' in train_data.columns]
lag2_products = [c + '_lag2' for c in product_cols if c + '_lag2' in train_data.columns]
lag3_products = [c + '_lag3' for c in product_cols if c + '_lag3' in train_data.columns]

if lag1_products:
    train_data['total_products_lag1'] = train_data[lag1_products].sum(axis=1)
if lag2_products:
    train_data['total_products_lag2'] = train_data[lag2_products].sum(axis=1)
if lag3_products:
    train_data['total_products_lag3'] = train_data[lag3_products].sum(axis=1)

# FLANK FEATURES (from 2nd place solution - THE MOST IMPORTANT!)
print("   Creating flank features...")

# Initialize aggregate flank counters
train_data['total_pos_flanks'] = 0
train_data['total_neg_flanks'] = 0

for product in product_cols:
    lag1 = product + '_lag1'
    lag2 = product + '_lag2'
    lag3 = product + '_lag3'

    if lag1 in train_data.columns:
        # Positive flank at lag1: didn't have product at lag1, has it now
        train_data[product + '_pos_flank'] = ((train_data[lag1] == 0) & (train_data[product] == 1)).astype(int)

        # Negative flank at lag1: had product at lag1, doesn't have it now
        train_data[product + '_neg_flank'] = ((train_data[lag1] == 1) & (train_data[product] == 0)).astype(int)

        # Count positive and negative flanks across all lags
        pos_flank_count = 0
        neg_flank_count = 0

        if lag2 in train_data.columns:
            pos_flank_count += ((train_data[lag2] == 0) & (train_data[lag1] == 1)).astype(int)
            neg_flank_count += ((train_data[lag2] == 1) & (train_data[lag1] == 0)).astype(int)

        if lag3 in train_data.columns:
            pos_flank_count += ((train_data[lag3] == 0) & (train_data[lag2] == 1)).astype(int)
            neg_flank_count += ((train_data[lag3] == 1) & (train_data[lag2] == 0)).astype(int)

        train_data[product + '_pos_flank_count'] = pos_flank_count
        train_data[product + '_neg_flank_count'] = neg_flank_count

        # Aggregate across all products
        train_data['total_pos_flanks'] += pos_flank_count
        train_data['total_neg_flanks'] += neg_flank_count

print(f"   Created flank features for all products")

# Feature list
feature_cols = ['age', 'antiguedad', 'renta', 'ind_nuevo', 'ind_actividad_cliente',
                'sexo', 'cod_prov', 'segmento', 'total_products']

# Add current products
feature_cols.extend(product_cols)

# Add lag features
for product in product_cols:
    for lag in ['_lag1', '_lag2', '_lag3']:
        if product + lag in train_data.columns:
            feature_cols.append(product + lag)

# Add flank features
for product in product_cols:
    for suffix in ['_pos_flank', '_neg_flank', '_pos_flank_count', '_neg_flank_count']:
        feat = product + suffix
        if feat in train_data.columns:
            feature_cols.append(feat)

# Add aggregate features
for feat in ['total_products_lag1', 'total_products_lag2', 'total_products_lag3',
             'total_pos_flanks', 'total_neg_flanks']:
    if feat in train_data.columns:
        feature_cols.append(feat)

print(f"   Total features: {len(feature_cols)}")

print("\n[3/5] Training XGBoost models...")

models = {}
for product in product_cols:
    product_next = product + '_next'

    if product_next not in train_data.columns:
        continue

    # Create target: customer adds this product next month
    current = train_data[product].values
    next_month = train_data[product_next].values
    y = ((current == 0) & (next_month == 1)).astype(int)

    n_pos = y.sum()

    # Skip products with too few positives (need at least 10 for meaningful learning)
    if n_pos < 10:
        print(f"\n   Skipping {product}: only {n_pos} positive(s)")
        continue

    print(f"\n   [{len(models)+1}] Training {product}...")
    print(f"      Positives: {n_pos:,} ({n_pos/len(y)*100:.3f}%)")

    X = train_data[feature_cols].values

    # Split for validation
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    # Calculate scale_pos_weight for class imbalance
    scale_pos_weight = (len(y_train) - y_train.sum()) / y_train.sum()

    # XGBoost parameters
    params = {
        'objective': 'binary:logistic',
        'eval_metric': 'logloss',
        'max_depth': 5,
        'eta': 0.1,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'scale_pos_weight': scale_pos_weight,
        'tree_method': 'hist',
        'seed': 42
    }

    dtrain = xgb.DMatrix(X_train, label=y_train)
    dval = xgb.DMatrix(X_val, label=y_val)

    model = xgb.train(
        params,
        dtrain,
        num_boost_round=100,
        evals=[(dtrain, 'train'), (dval, 'val')],
        early_stopping_rounds=10,
        verbose_eval=20
    )

    models[product] = model
    print(f"      ✓ Trained {product} (best iteration: {model.best_iteration})")

print(f"\n   Successfully trained {len(models)} XGBoost models")

print("\n[4/5] Saving models...")
with open('pkl/models_xgboost_lag.pkl', 'wb') as f:
    pickle.dump({
        'models': models,
        'feature_cols': feature_cols,
        'product_cols': product_cols
    }, f)

print("   Models saved to: pkl/models_xgboost_lag.pkl")

print("\n" + "=" * 80)
print("XGBOOST TRAINING COMPLETE!")
print("=" * 80)
print(f"Trained {len(models)} XGBoost models")
print(f"Training samples: {len(train_data):,}")
print(f"Features per model: {len(feature_cols)}")
print("\nNext: Run predict_xgboost_lag.py to generate submission")
print("=" * 80)
