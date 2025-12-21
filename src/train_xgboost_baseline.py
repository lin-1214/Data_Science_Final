import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
import pickle
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("SANTANDER - XGBOOST BASELINE (No Lag, No Temporal, No Flank)")
print("=" * 80)
print("\nMinimal baseline approach:")
print("1. Single model (NO temporal ensemble)")
print("2. NO lag features")
print("3. NO flank features")
print("4. Demographics + current products only")
print("5. SAME training parameters as full model for fair comparison")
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

    # Total products (current only, no lag)
    df['total_products'] = df[product_cols].sum(axis=1)
    # NO lag total products for this baseline
    # lag1_products = [c + '_lag1' for c in product_cols if c + '_lag1' in df.columns]
    # lag2_products = [c + '_lag2' for c in product_cols if c + '_lag2' in df.columns]
    # lag3_products = [c + '_lag3' for c in product_cols if c + '_lag3' in df.columns]
    #
    # if lag1_products:
    #     df['total_products_lag1'] = df[lag1_products].sum(axis=1)
    # if lag2_products:
    #     df['total_products_lag2'] = df[lag2_products].sum(axis=1)
    # if lag3_products:
    #     df['total_products_lag3'] = df[lag3_products].sum(axis=1)

    # NO flank features for baseline
    # df = create_flank_features(df)

    return df

print("\n[1/4] Loading training data...")
train = pd.read_csv('santander-product-recommendation/train_ver2.csv', dtype={'ncodpers': int})
dates = sorted(train['fecha_dato'].unique())
print(f"   Available dates: {len(dates)} months")

# NO temporal ensemble for baseline - just use most recent data
temporal_windows = [
    {
        'name': 'baseline',
        'months': list(range(len(dates) - 5, len(dates) - 1)),  # Same 4 month pairs as "recent" window
        'weight': 1.0  # Single model, no ensemble
    }
]

print(f"\n[2/4] Training {len(temporal_windows)} temporal models...")

all_models = {}  # {window_name: {product: model}}

for window_idx, window in enumerate(temporal_windows):
    print(f"\n{'='*80}")
    print(f"TEMPORAL WINDOW {window_idx+1}/{len(temporal_windows)}: {window['name'].upper()}")
    print(f"Weight: {window['weight']:.2f}")
    print(f"{'='*80}")

    # Create training data for this window (no lag required)
    training_months = []
    for i in window['months']:
        if i < len(dates) - 1:
            t = dates[i]
            t_plus1 = dates[i + 1]
            training_months.append((None, None, None, t, t_plus1))

    print(f"\n   Creating training data from {len(training_months)} month pairs...")

    all_training_data = []
    for t_minus3, t_minus2, t_minus1, t, t_plus1 in training_months:
        print(f"   Processing {t} -> {t_plus1}")

        # NO lag data - only current (t) and next (t+1)
        data_t = train[train['fecha_dato'] == t].copy()
        data_t_plus1 = train[train['fecha_dato'] == t_plus1][['ncodpers'] + product_cols].copy()

        # Only merge with next month (no lag merges)
        merged = data_t.merge(data_t_plus1, on='ncodpers', how='left', suffixes=('', '_next'))

        all_training_data.append(merged)

    train_data = pd.concat(all_training_data, ignore_index=True)
    print(f"\n   Total training samples: {len(train_data):,}")

    print("   Feature engineering...")
    train_data = prepare_features(train_data)

    # Build feature list
    feature_cols = ['age', 'antiguedad', 'renta', 'ind_nuevo', 'ind_actividad_cliente',
                    'sexo', 'cod_prov', 'segmento', 'total_products']
    feature_cols.extend(product_cols)

    # NO lag features for this baseline
    # for product in product_cols:
    #     for lag in ['_lag1', '_lag2', '_lag3']:
    #         if product + lag in train_data.columns:
    #             feature_cols.append(product + lag)

    # NO flank features for baseline
    # for product in product_cols:
    #     for suffix in ['_pos_flank', '_neg_flank', '_pos_flank_count', '_neg_flank_count']:
    #         feat = product + suffix
    #         if feat in train_data.columns:
    #             feature_cols.append(feat)

    # NO lag total products
    # for feat in ['total_products_lag1', 'total_products_lag2', 'total_products_lag3']:
    #     if feat in train_data.columns:
    #         feature_cols.append(feat)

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

        params = {
            'objective': 'binary:logistic',
            'eval_metric': 'logloss',
            'max_depth': 7,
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

print("\n[3/4] Saving baseline model...")
with open('pkl/models_xgboost_baseline.pkl', 'wb') as f:
    pickle.dump({
        'temporal_models': all_models,
        'product_cols': product_cols
    }, f)

print("   Models saved to: pkl/models_xgboost_baseline.pkl")

print("\n" + "=" * 80)
print("BASELINE TRAINING COMPLETE!")
print("=" * 80)
print(f"Trained 1 baseline model (no temporal ensemble)")
for window in temporal_windows:
    n_models = len(all_models[window['name']]['models'])
    print(f"  {window['name']:10s}: {n_models} models")
print("\nBaseline characteristics:")
print("  ✗ NO temporal ensemble (single time window)")
print("  ✗ NO flank features")
print("  ✓ Same XGBoost parameters as full model")
print("  ✓ Same training process")
print("\nNext: Run predict_xgboost_baseline.py")
print("=" * 80)
