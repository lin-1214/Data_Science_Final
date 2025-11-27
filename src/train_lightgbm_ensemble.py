import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import lightgbm as lgb
import pickle
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("SANTANDER PRODUCT RECOMMENDATION - LIGHTGBM ENSEMBLE MODEL")
print("=" * 80)
print("\nAdvanced Features:")
print("1. LightGBM (faster & often better than XGBoost)")
print("2. Advanced feature engineering")
print("3. More training data (6 months)")
print("4. Product interaction features")
print("5. Customer segmentation features")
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

def advanced_feature_engineering(df):
    """Advanced feature engineering with interaction and temporal features"""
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
    df['cod_prov'] = pd.to_numeric(df['cod_prov'], errors='coerce').fillna(0).astype(int)

    segment_map = {'01 - TOP': 3, '02 - PARTICULARES': 2, '03 - UNIVERSITARIO': 1}
    df['segmento_encoded'] = df['segmento'].map(segment_map).fillna(0).astype(int)

    # === ADVANCED FEATURES ===

    # 1. Total products owned
    df['total_products'] = df[product_cols].sum(axis=1)

    # 2. Age groups (important for product preferences)
    df['age_group'] = pd.cut(df['age'], bins=[0, 25, 35, 45, 55, 65, 100],
                              labels=[0, 1, 2, 3, 4, 5]).astype(int)

    # 3. Income groups
    try:
        df['income_group'] = pd.qcut(df['renta'], q=5, labels=False, duplicates='drop').astype(int)
    except:
        df['income_group'] = pd.cut(df['renta'], bins=5, labels=False).astype(int)

    # 4. Tenure groups (how long customer has been with bank)
    df['tenure_group'] = pd.cut(df['antiguedad'],
                                  bins=[-1, 6, 12, 24, 60, 1000],
                                  labels=[0, 1, 2, 3, 4]).astype(int)

    # 5. Customer value (products * income)
    df['customer_value'] = df['total_products'] * np.log1p(df['renta'])

    # 6. Product category counts
    # Savings products
    savings_products = ['ind_ahor_fin_ult1', 'ind_deco_fin_ult1',
                        'ind_deme_fin_ult1', 'ind_dela_fin_ult1']
    df['num_savings_products'] = df[[p for p in savings_products if p in df.columns]].sum(axis=1)

    # Account products
    account_products = ['ind_cco_fin_ult1', 'ind_cno_fin_ult1', 'ind_ctop_fin_ult1',
                        'ind_ctpp_fin_ult1', 'ind_ctma_fin_ult1', 'ind_ecue_fin_ult1']
    df['num_account_products'] = df[[p for p in account_products if p in df.columns]].sum(axis=1)

    # Investment products
    investment_products = ['ind_fond_fin_ult1', 'ind_valo_fin_ult1', 'ind_plan_fin_ult1']
    df['num_investment_products'] = df[[p for p in investment_products if p in df.columns]].sum(axis=1)

    # Credit products
    credit_products = ['ind_tjcr_fin_ult1', 'ind_pres_fin_ult1', 'ind_hip_fin_ult1']
    df['num_credit_products'] = df[[p for p in credit_products if p in df.columns]].sum(axis=1)

    # 7. Key product combinations (interaction features)
    if 'ind_cco_fin_ult1' in df.columns and 'ind_nomina_ult1' in df.columns:
        df['has_cco_and_nomina'] = (df['ind_cco_fin_ult1'] & df['ind_nomina_ult1']).astype(int)

    if 'ind_cco_fin_ult1' in df.columns and 'ind_recibo_ult1' in df.columns:
        df['has_cco_and_recibo'] = (df['ind_cco_fin_ult1'] & df['ind_recibo_ult1']).astype(int)

    # 8. Customer segment features
    df['is_new_customer'] = (df['ind_nuevo'] == 1).astype(int)
    df['is_young_professional'] = ((df['age'] < 35) & (df['renta'] > df['renta'].median())).astype(int)
    df['is_high_value'] = ((df['renta'] > df['renta'].quantile(0.75)) &
                            (df['total_products'] >= 3)).astype(int)

    return df

print("\n[1/5] Loading training data...")
print("   Using 6 months of data for stronger patterns...")

train = pd.read_csv('../santander-product-recommendation/train_ver2.csv',
                    dtype={'ncodpers': int})

dates = sorted(train['fecha_dato'].unique())
print(f"   Available dates: {len(dates)} months from {dates[0]} to {dates[-1]}")

# Use more training pairs for better learning
training_pairs = [
    (dates[-7], dates[-6]),  # 2015-11 -> 2015-12
    (dates[-6], dates[-5]),  # 2015-12 -> 2016-01
    (dates[-5], dates[-4]),  # 2016-01 -> 2016-02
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

    merged = data_t.merge(data_t1[['ncodpers'] + product_cols],
                          on='ncodpers', suffixes=('', '_next'))

    print(f"      Customers: {len(merged)}")
    all_training_data.append(merged)

train_data = pd.concat(all_training_data, ignore_index=True)
print(f"\n   Total training samples: {len(train_data):,}")

print("\n[2/5] Advanced feature engineering...")
train_data = advanced_feature_engineering(train_data)

# Define feature columns (now with advanced features)
feature_cols = (
    product_cols +  # Current product ownership (24 features)
    ['age', 'antiguedad', 'renta', 'ind_nuevo', 'ind_actividad_cliente',
     'sexo', 'cod_prov', 'segmento_encoded'] +  # Basic demographics (8 features)
    ['total_products', 'age_group', 'income_group', 'tenure_group',
     'customer_value', 'num_savings_products', 'num_account_products',
     'num_investment_products', 'num_credit_products'] +  # Advanced features (9 features)
    ['has_cco_and_nomina', 'has_cco_and_recibo', 'is_new_customer',
     'is_young_professional', 'is_high_value']  # Interaction features (5 features)
)

X = train_data[feature_cols].values
print(f"   Feature matrix shape: {X.shape}")
print(f"   Total features: {len(feature_cols)} (vs 33 in basic XGBoost)")

# Create target labels
print("\n[3/5] Creating target labels (new product additions)...")
targets = {}
for product in product_cols:
    product_next = product + '_next'
    current = train_data[product].values
    next_month = pd.to_numeric(train_data[product_next], errors='coerce').fillna(0).astype(int).values

    targets[product] = ((current == 0) & (next_month == 1)).astype(int)

    pos_count = targets[product].sum()
    pos_rate = pos_count / len(targets[product]) * 100
    if pos_count > 100:  # Only show products with enough data
        print(f"   {product:25s}: {pos_count:6d} positives ({pos_rate:5.3f}%)")

print("\n[4/5] Training LightGBM models...")
print("   LightGBM is faster and often outperforms XGBoost!")
print("   Using advanced hyperparameters for better performance...")

models = {}
trained_count = 0

# Focus on products that are frequently added
top_products = [
    'ind_recibo_ult1', 'ind_nom_pens_ult1', 'ind_nomina_ult1', 'ind_tjcr_fin_ult1',
    'ind_cco_fin_ult1', 'ind_ecue_fin_ult1', 'ind_cno_fin_ult1', 'ind_reca_fin_ult1',
    'ind_ctop_fin_ult1', 'ind_ctma_fin_ult1', 'ind_ctpp_fin_ult1', 'ind_ahor_fin_ult1'
]

for product in top_products:
    y = targets[product]

    if y.sum() < 100:
        print(f"   Skipping {product} (too few positives)")
        continue

    # Calculate scale_pos_weight for imbalanced data
    neg_count = len(y) - y.sum()
    pos_count = y.sum()
    scale_pos_weight = neg_count / max(pos_count, 1)

    # LightGBM parameters (optimized for competition)
    params = {
        'objective': 'binary',
        'metric': 'binary_logloss',
        'boosting_type': 'gbdt',
        'num_leaves': 31,
        'max_depth': 7,
        'learning_rate': 0.05,
        'n_estimators': 100,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'reg_alpha': 0.1,
        'reg_lambda': 0.1,
        'min_child_samples': 20,
        'scale_pos_weight': scale_pos_weight,
        'random_state': 42,
        'n_jobs': -1,
        'verbose': -1
    }

    model = lgb.LGBMClassifier(**params)
    model.fit(X, y)
    models[product] = model

    trained_count += 1
    print(f"   [{trained_count}/{len(top_products)}] Trained {product}")

print(f"\n   Successfully trained {len(models)} LightGBM models")

print("\n[5/5] Saving advanced models...")
with open('../pkl/models_lightgbm_ensemble.pkl', 'wb') as f:
    pickle.dump({
        'models': models,
        'feature_cols': feature_cols,
        'product_cols': product_cols,
        'top_products': top_products,
        'model_type': 'lightgbm_ensemble'
    }, f)

print("   Models saved to: pkl/models_lightgbm_ensemble.pkl")

print("\n" + "=" * 80)
print("LIGHTGBM ENSEMBLE TRAINING COMPLETE!")
print("=" * 80)
print(f"Trained {len(models)} LightGBM models with advanced features")
print(f"Training samples: {len(train_data):,}")
print(f"Features: {len(feature_cols)} (vs 33 in basic model)")
print("\nKey Improvements:")
print("1. LightGBM algorithm (faster & more accurate)")
print("2. 2x more training data (6 months vs 3)")
print("3. 46 features vs 33 (advanced feature engineering)")
print("4. Product category groupings")
print("5. Customer segmentation")
print("6. Interaction features between products")
print("\nNext: Run predict_lightgbm_ensemble.py to generate submission")
print("=" * 80)
