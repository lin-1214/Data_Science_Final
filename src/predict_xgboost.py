import pandas as pd
import numpy as np
import pickle
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("GENERATING PREDICTIONS FOR TEST SET")
print("=" * 80)

# Load trained models
print("\n[1/4] Loading trained models...")
with open('models.pkl', 'rb') as f:
    saved_data = pickle.load(f)

models = saved_data['models']
feature_cols = saved_data['feature_cols']
product_cols = saved_data['product_cols']
top_products = saved_data['top_products']

print(f"   Loaded {len(models)} models")
print(f"   Products: {list(models.keys())}")

def prepare_features(df):
    """Prepare features from raw data"""
    df = df.copy()

    # Convert product columns to numeric (test data has current ownership)
    for col in product_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype(int)

    # Clean demographic features
    df['age'] = pd.to_numeric(df['age'], errors='coerce')
    df['age'] = df['age'].fillna(40).clip(18, 100)  # Use median age

    df['antiguedad'] = pd.to_numeric(df['antiguedad'], errors='coerce')
    df['antiguedad'] = df['antiguedad'].fillna(0).clip(0, 1000)

    df['renta'] = pd.to_numeric(df['renta'], errors='coerce')
    df['renta'] = df['renta'].fillna(101850)  # Use median income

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

print("\n[2/4] Loading and preparing test data...")
test = pd.read_csv('santander-product-recommendation/test_ver2.csv',
                   dtype={'ncodpers': int})
print(f"   Test samples: {len(test)}")

# We need the last month of training data to get current product ownership
print("   Loading last month of training data for product history...")
train = pd.read_csv('santander-product-recommendation/train_ver2.csv',
                    dtype={'ncodpers': int})
train_last = train[train['fecha_dato'] == '2016-05-28'].copy()
print(f"   Training samples from 2016-05-28: {len(train_last)}")

# Merge test with last month's product ownership
test_merged = test.merge(train_last[['ncodpers'] + product_cols],
                         on='ncodpers', how='left', suffixes=('', '_last'))

# For customers not in training, fill with 0 (new customers)
for col in product_cols:
    col_last = col + '_last'
    if col_last in test_merged.columns:
        test_merged[col] = test_merged[col_last].fillna(0)
        test_merged.drop(col_last, axis=1, inplace=True)
    elif col not in test_merged.columns:
        test_merged[col] = 0

print(f"   Merged test samples: {len(test_merged)}")

# Prepare features
test_merged = prepare_features(test_merged)
X_test = test_merged[feature_cols].values
print(f"   Test feature matrix: {X_test.shape}")

print("\n[3/4] Generating predictions...")
# For each customer, predict probability of adding each product
predictions = {}

for product in models.keys():
    print(f"   Predicting {product}...")
    model = models[product]
    # Predict probabilities
    pred_proba = model.predict_proba(X_test)[:, 1]
    predictions[product] = pred_proba

# Create predictions dataframe
pred_df = pd.DataFrame(predictions)

# For each customer, set probability to 0 for products they already own
print("\n   Filtering out products customers already own...")
for product in pred_df.columns:
    already_own = test_merged[product].values == 1
    pred_df.loc[already_own, product] = 0

print("\n[4/4] Creating submission file...")
# For each customer, recommend top 7 products by probability
recommendations = []

for idx in range(len(pred_df)):
    # Get probabilities for this customer
    probs = pred_df.iloc[idx]

    # Sort products by probability (descending)
    top_products_list = probs.sort_values(ascending=False).head(7).index.tolist()

    # If we have fewer than 7 predictions with non-zero probability,
    # fill with most popular products
    if len(top_products_list) < 7 or probs[top_products_list[0]] == 0:
        # Fall back to naive approach for customers with no clear signal
        top_products_list = ['ind_cco_fin_ult1', 'ind_recibo_ult1', 'ind_ctop_fin_ult1',
                            'ind_ecue_fin_ult1', 'ind_cno_fin_ult1', 'ind_nom_pens_ult1',
                            'ind_nomina_ult1']

    recommendations.append(' '.join(top_products_list[:7]))

    if (idx + 1) % 100000 == 0:
        print(f"   Processed {idx + 1}/{len(pred_df)} customers...")

# Create submission
submission = pd.DataFrame({
    'ncodpers': test_merged['ncodpers'],
    'added_products': recommendations
})

output_file = 'santander-product-recommendation/ml_model_submission.csv'
submission.to_csv(output_file, index=False)

print(f"\n   Submission saved to: {output_file}")
print(f"   Total predictions: {len(submission)}")

# Sample some predictions
print("\n   Sample predictions:")
print(submission.head(10))

print("\n" + "=" * 80)
print("PREDICTION COMPLETE!")
print("=" * 80)
print(f"Created submission file: {output_file}")
print("This file is ready to submit to Kaggle!")
print("\nThis ML model uses:")
print("- XGBoost classifiers trained on 2.7M customer records")
print("- Features: current product ownership + demographics")
print("- Personalized recommendations based on predicted probabilities")
print("=" * 80)
