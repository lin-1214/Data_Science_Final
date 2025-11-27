import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
import pickle
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("SANTANDER - XGBOOST TEMPORAL ENSEMBLE (Based on 2nd place solution)")
print("=" * 80)
print("\nKey approach:")
print("1. Train separate models on different time periods")
print("2. More recent models get higher weight")
print("3. Each model captures different patterns over time")
print("=" * 80)

product_cols = [
    'ind_ahor_fin_ult1', 'ind_aval_fin_ult1', 'ind_cco_fin_ult1', 'ind_cder_fin_ult1',
    'ind_cno_fin_ult1', 'ind_ctju_fin_ult1', 'ind_ctma_fin_ult1', 'ind_ctop_fin_ult1',
    'ind_ctpp_fin_ult1', 'ind_deco_fin_ult1', 'ind_deme_fin_ult1', 'ind_dela_fin_ult1',
    'ind_ecue_fin_ult1', 'ind_fond_fin_ult1', 'ind_hip_fin_ult1', 'ind_plan_fin_ult1',
    'ind_pres_fin_ult1', 'ind_reca_fin_ult1', 'ind_tjcr_fin_ult1', 'ind_valo_fin_ult1',
    'ind_viv_fin_ult1', 'ind_nomina_ult1', 'ind_nom_pens_ult1', 'ind_recibo_ult1'
]

def create_flank_features(df):
    """Create flank features for a dataframe"""
    df['total_pos_flanks'] = 0
    df['total_neg_flanks'] = 0

    for product in product_cols:
        lag1 = product + '_lag1'
        lag2 = product + '_lag2'
        lag3 = product + '_lag3'

        if lag1 in df.columns:
            df[product + '_pos_flank'] = ((df[lag1] == 0) & (df[product] == 1)).astype(int)
            df[product + '_neg_flank'] = ((df[lag1] == 1) & (df[product] == 0)).astype(int)

            pos_flank_count = 0
            neg_flank_count = 0

            if lag2 in df.columns:
                pos_flank_count += ((df[lag2] == 0) & (df[lag1] == 1)).astype(int)
                neg_flank_count += ((df[lag2] == 1) & (df[lag1] == 0)).astype(int)

            if lag3 in df.columns:
                pos_flank_count += ((df[lag3] == 0) & (df[lag2] == 1)).astype(int)
                neg_flank_count += ((df[lag3] == 1) & (df[lag2] == 0)).astype(int)

            df[product + '_pos_flank_count'] = pos_flank_count
            df[product + '_neg_flank_count'] = neg_flank_count

            df['total_pos_flanks'] += pos_flank_count
            df['total_neg_flanks'] += neg_flank_count

    return df

def prepare_features(df):
    """Prepare all features"""
    # Convert products
    for col in product_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype(int)
        for lag in ['_lag1', '_lag2', '_lag3', '_next']:
            lag_col = col + lag
            if lag_col in df.columns:
                df[lag_col] = pd.to_numeric(df[lag_col], errors='coerce').fillna(0).astype(int)

    # Demographics
    df['age'] = pd.to_numeric(df['age'], errors='coerce').fillna(40).clip(18, 100)
    df['antiguedad'] = pd.to_numeric(df['antiguedad'], errors='coerce').fillna(0).clip(0, 1000)
    df['renta'] = pd.to_numeric(df['renta'], errors='coerce').fillna(101850)
    df['ind_nuevo'] = pd.to_numeric(df['ind_nuevo'], errors='coerce').fillna(0).astype(int)
    df['ind_actividad_cliente'] = pd.to_numeric(df['ind_actividad_cliente'], errors='coerce').fillna(0).astype(int)
    df['sexo'] = df['sexo'].map({'H': 1, 'V': 0}).fillna(0).astype(int)
    df['cod_prov'] = pd.to_numeric(df['cod_prov'], errors='coerce').fillna(0).astype(int)

    segment_map = {'01 - TOP': 3, '02 - PARTICULARES': 2, '03 - UNIVERSITARIO': 1}
    df['segmento'] = df['segmento'].map(segment_map).fillna(0).astype(int)

    # Total products
    df['total_products'] = df[product_cols].sum(axis=1)
    lag1_products = [c + '_lag1' for c in product_cols if c + '_lag1' in df.columns]
    lag2_products = [c + '_lag2' for c in product_cols if c + '_lag2' in df.columns]
    lag3_products = [c + '_lag3' for c in product_cols if c + '_lag3' in df.columns]

    if lag1_products:
        df['total_products_lag1'] = df[lag1_products].sum(axis=1)
    if lag2_products:
        df['total_products_lag2'] = df[lag2_products].sum(axis=1)
    if lag3_products:
        df['total_products_lag3'] = df[lag3_products].sum(axis=1)

    # Flank features
    df = create_flank_features(df)

    # HOUSEHOLD FEATURES (from 2nd place solution)
    # People with same income (renta) likely from same household
    # About 30% of users have non-unique renta
    if 'renta' in df.columns:
        renta_counts = df.groupby('renta').size()
        df['household_size'] = df['renta'].map(renta_counts)
        df['is_household'] = (df['household_size'] > 1).astype(int)
        # Normalize household size (cap at 10 to avoid outliers)
        df['household_size_norm'] = df['household_size'].clip(1, 10) / 10
    else:
        df['household_size'] = 1
        df['is_household'] = 0
        df['household_size_norm'] = 0.1

    return df

print("\n[1/4] Loading training data...")
train = pd.read_csv('santander-product-recommendation/train_ver2.csv', dtype={'ncodpers': int})
dates = sorted(train['fecha_dato'].unique())
print(f"   Available dates: {len(dates)} months")

# Define temporal windows (like 2nd place solution)
# Each window is a contiguous set of months
temporal_windows = [
    {
        'name': 'early',
        'months': list(range(len(dates) - 13, len(dates) - 9)),  # 4 month pairs
        'weight': 0.15
    },
    {
        'name': 'mid',
        'months': list(range(len(dates) - 9, len(dates) - 5)),  # 4 month pairs
        'weight': 0.25
    },
    {
        'name': 'recent',
        'months': list(range(len(dates) - 5, len(dates) - 1)),  # 4 month pairs
        'weight': 0.60  # Most recent gets highest weight
    }
]

print(f"\n[2/4] Training {len(temporal_windows)} temporal models...")

all_models = {}  # {window_name: {product: model}}

for window_idx, window in enumerate(temporal_windows):
    print(f"\n{'='*80}")
    print(f"TEMPORAL WINDOW {window_idx+1}/{len(temporal_windows)}: {window['name'].upper()}")
    print(f"Weight: {window['weight']:.2f}")
    print(f"{'='*80}")

    # Create training data for this window
    training_months = []
    for i in window['months']:
        if i >= 3 and i < len(dates) - 1:
            t_minus3 = dates[i - 3]
            t_minus2 = dates[i - 2]
            t_minus1 = dates[i - 1]
            t = dates[i]
            t_plus1 = dates[i + 1]
            training_months.append((t_minus3, t_minus2, t_minus1, t, t_plus1))

    print(f"\n   Creating training data from {len(training_months)} month pairs...")

    all_training_data = []
    for t_minus3, t_minus2, t_minus1, t, t_plus1 in training_months:
        print(f"   Processing {t} -> {t_plus1}")

        data_t_minus3 = train[train['fecha_dato'] == t_minus3][['ncodpers'] + product_cols].copy()
        data_t_minus2 = train[train['fecha_dato'] == t_minus2][['ncodpers'] + product_cols].copy()
        data_t_minus1 = train[train['fecha_dato'] == t_minus1][['ncodpers'] + product_cols].copy()
        data_t = train[train['fecha_dato'] == t].copy()
        data_t_plus1 = train[train['fecha_dato'] == t_plus1][['ncodpers'] + product_cols].copy()

        merged = data_t.merge(data_t_minus1, on='ncodpers', how='left', suffixes=('', '_lag1'))
        merged = merged.merge(data_t_minus2, on='ncodpers', how='left', suffixes=('', '_lag2'))
        merged = merged.merge(data_t_minus3, on='ncodpers', how='left', suffixes=('', '_lag3'))
        merged = merged.merge(data_t_plus1[['ncodpers'] + product_cols], on='ncodpers',
                             how='left', suffixes=('', '_next'))

        all_training_data.append(merged)

    train_data = pd.concat(all_training_data, ignore_index=True)
    print(f"\n   Total training samples: {len(train_data):,}")

    print("   Feature engineering...")
    train_data = prepare_features(train_data)

    # Build feature list
    feature_cols = ['age', 'antiguedad', 'renta', 'ind_nuevo', 'ind_actividad_cliente',
                    'sexo', 'cod_prov', 'segmento', 'total_products']
    feature_cols.extend(product_cols)

    for product in product_cols:
        for lag in ['_lag1', '_lag2', '_lag3']:
            if product + lag in train_data.columns:
                feature_cols.append(product + lag)

    for product in product_cols:
        for suffix in ['_pos_flank', '_neg_flank', '_pos_flank_count', '_neg_flank_count']:
            feat = product + suffix
            if feat in train_data.columns:
                feature_cols.append(feat)

    for feat in ['total_products_lag1', 'total_products_lag2', 'total_products_lag3',
                 'total_pos_flanks', 'total_neg_flanks']:
        if feat in train_data.columns:
            feature_cols.append(feat)

    # Add household features
    for feat in ['household_size', 'is_household', 'household_size_norm']:
        if feat in train_data.columns:
            feature_cols.append(feat)

    print(f"   Total features: {len(feature_cols)}")

    # Train models for each product
    window_models = {}

    for product in product_cols:
        product_next = product + '_next'

        if product_next not in train_data.columns:
            continue

        current = train_data[product].values
        next_month = train_data[product_next].values
        y = ((current == 0) & (next_month == 1)).astype(int)

        n_pos = y.sum()

        if n_pos < 10:
            print(f"   Skipping {product}: only {n_pos} positive(s)")
            continue

        print(f"   [{len(window_models)+1}] Training {product} (positives: {n_pos:,})")

        X = train_data[feature_cols].values
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

        scale_pos_weight = (len(y_train) - y_train.sum()) / y_train.sum()

        # ADAPTIVE MAX_DEPTH (from 2nd place solution)
        # More positives → deeper trees (can learn more complex patterns)
        if n_pos > 10000:
            max_depth = 7
        elif n_pos > 1000:
            max_depth = 6
        else:
            max_depth = 5

        params = {
            'objective': 'binary:logistic',
            'eval_metric': 'logloss',
            'max_depth': max_depth,
            'eta': 0.1,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'scale_pos_weight': scale_pos_weight,
            'tree_method': 'hist',
            'seed': 42
        }

        print(f"      Using max_depth={max_depth} (based on {n_pos} positives)")

        dtrain = xgb.DMatrix(X_train, label=y_train)
        dval = xgb.DMatrix(X_val, label=y_val)

        model = xgb.train(
            params,
            dtrain,
            num_boost_round=100,
            evals=[(dval, 'val')],
            early_stopping_rounds=10,
            verbose_eval=False
        )

        window_models[product] = model

    all_models[window['name']] = {
        'models': window_models,
        'weight': window['weight'],
        'feature_cols': feature_cols
    }

    print(f"\n   ✓ Trained {len(window_models)} models for {window['name']} period")

print("\n[3/4] Saving temporal ensemble...")
with open('pkl/models_xgboost_temporal_ensemble.pkl', 'wb') as f:
    pickle.dump({
        'temporal_models': all_models,
        'product_cols': product_cols
    }, f)

print("   Models saved to: pkl/models_xgboost_temporal_ensemble.pkl")

print("\n" + "=" * 80)
print("TEMPORAL ENSEMBLE TRAINING COMPLETE!")
print("=" * 80)
print(f"Trained {len(temporal_windows)} temporal windows")
for window in temporal_windows:
    n_models = len(all_models[window['name']]['models'])
    print(f"  {window['name']:10s}: {n_models} models, weight={window['weight']:.2f}")
print("\nNext: Run predict_xgboost_temporal_ensemble.py")
print("=" * 80)
