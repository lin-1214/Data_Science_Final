import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import pickle
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("GENERATING PREDICTIONS - NEURAL NETWORK TEMPORAL ENSEMBLE")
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
    """Create flank features"""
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

class ProductNN(nn.Module):
    """Neural network for product recommendation - optimized for tabular data"""
    def __init__(self, input_dim):
        super(ProductNN, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.1),

            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.1),

            nn.Linear(64, 1)  # No sigmoid! Will apply it during prediction
        )

    def forward(self, x):
        return self.network(x).squeeze()

print("\n[1/4] Loading temporal ensemble models...")
with open('pkl/models_nn_temporal_ensemble.pkl', 'rb') as f:
    saved = pickle.load(f)
    temporal_models = saved['temporal_models']

print(f"   Loaded {len(temporal_models)} temporal windows")
for window_name, window_data in temporal_models.items():
    n_models = len(window_data['models'])
    weight = window_data['weight']
    print(f"     {window_name:10s}: {n_models} models, weight={weight:.2f}")

print("\n[2/4] Loading and preparing test data...")
test = pd.read_csv('santander-product-recommendation/test_ver2.csv', dtype={'ncodpers': int})
print(f"   Test samples: {len(test)}")

train = pd.read_csv('santander-product-recommendation/train_ver2.csv', dtype={'ncodpers': int})
dates = sorted(train['fecha_dato'].unique())

t_minus3 = dates[-3]
t_minus2 = dates[-2]
t_minus1 = dates[-1]

print(f"   Using lags from: {t_minus3}, {t_minus2}, {t_minus1}")

data_t_minus3 = train[train['fecha_dato'] == t_minus3][['ncodpers'] + product_cols].copy()
data_t_minus2 = train[train['fecha_dato'] == t_minus2][['ncodpers'] + product_cols].copy()
data_t_minus1 = train[train['fecha_dato'] == t_minus1][['ncodpers'] + product_cols].copy()

test_merged = test.merge(data_t_minus1, on='ncodpers', how='left', suffixes=('', '_lag1'))
test_merged = test_merged.merge(data_t_minus2, on='ncodpers', how='left', suffixes=('', '_lag2'))
test_merged = test_merged.merge(data_t_minus3, on='ncodpers', how='left', suffixes=('', '_lag3'))

print("   Feature engineering...")

for col in product_cols:
    if col in test_merged.columns:
        test_merged[col] = pd.to_numeric(test_merged[col], errors='coerce').fillna(0).astype(int)
    else:
        test_merged[col] = 0

    for lag in ['_lag1', '_lag2', '_lag3']:
        lag_col = col + lag
        if lag_col in test_merged.columns:
            test_merged[lag_col] = pd.to_numeric(test_merged[lag_col], errors='coerce').fillna(0).astype(int)
        else:
            test_merged[lag_col] = 0

test_merged['age'] = pd.to_numeric(test_merged['age'], errors='coerce').fillna(40).clip(18, 100)
test_merged['antiguedad'] = pd.to_numeric(test_merged['antiguedad'], errors='coerce').fillna(0).clip(0, 1000)
test_merged['renta'] = pd.to_numeric(test_merged['renta'], errors='coerce').fillna(101850)
test_merged['ind_nuevo'] = pd.to_numeric(test_merged['ind_nuevo'], errors='coerce').fillna(0).astype(int)
test_merged['ind_actividad_cliente'] = pd.to_numeric(test_merged['ind_actividad_cliente'], errors='coerce').fillna(0).astype(int)
test_merged['sexo'] = test_merged['sexo'].map({'H': 1, 'V': 0}).fillna(0).astype(int)
test_merged['cod_prov'] = pd.to_numeric(test_merged['cod_prov'], errors='coerce').fillna(0).astype(int)

segment_map = {'01 - TOP': 3, '02 - PARTICULARES': 2, '03 - UNIVERSITARIO': 1}
test_merged['segmento'] = test_merged['segmento'].map(segment_map).fillna(0).astype(int)

test_merged['total_products'] = test_merged[product_cols].sum(axis=1)
lag1_products = [c + '_lag1' for c in product_cols if c + '_lag1' in test_merged.columns]
lag2_products = [c + '_lag2' for c in product_cols if c + '_lag2' in test_merged.columns]
lag3_products = [c + '_lag3' for c in product_cols if c + '_lag3' in test_merged.columns]

if lag1_products:
    test_merged['total_products_lag1'] = test_merged[lag1_products].sum(axis=1)
if lag2_products:
    test_merged['total_products_lag2'] = test_merged[lag2_products].sum(axis=1)
if lag3_products:
    test_merged['total_products_lag3'] = test_merged[lag3_products].sum(axis=1)

test_merged = create_flank_features(test_merged)

print("\n[3/4] Generating ensemble predictions...")

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"   Using device: {device}")

# Collect all products that appear in any temporal model
all_products = set()
for window_name, window_data in temporal_models.items():
    all_products.update(window_data['models'].keys())

all_products = sorted(all_products)
print(f"   Total products to predict: {len(all_products)}")

# Initialize prediction accumulator
ensemble_predictions = {product: np.zeros(len(test_merged)) for product in all_products}

# Generate predictions from each temporal window
for window_name, window_data in temporal_models.items():
    print(f"\n   Predicting with {window_name} models (weight={window_data['weight']:.2f})...")

    models = window_data['models']
    scalers = window_data['scalers']
    feature_cols = window_data['feature_cols']
    weight = window_data['weight']

    # Ensure all features exist
    for col in feature_cols:
        if col not in test_merged.columns:
            test_merged[col] = 0

    X_test = test_merged[feature_cols].values

    for product in models.keys():
        model = models[product]
        scaler = scalers[product]

        # Scale features
        X_test_scaled = scaler.transform(X_test)
        X_tensor = torch.FloatTensor(X_test_scaled).to(device)

        # Predict in batches to avoid memory issues
        model = model.to(device)
        model.eval()

        batch_size = 2048
        predictions = []

        with torch.no_grad():
            for i in range(0, len(X_tensor), batch_size):
                batch = X_tensor[i:i+batch_size]
                logits = model(batch)
                # Apply sigmoid to convert logits to probabilities
                preds = torch.sigmoid(logits).cpu().numpy()
                predictions.extend(preds)

        ensemble_predictions[product] += weight * np.array(predictions)

pred_df = pd.DataFrame(ensemble_predictions)

# Filter out products already owned
print("\n   Filtering products already owned...")
for product in pred_df.columns:
    if product in test_merged.columns:
        already_own = test_merged[product].values == 1
        pred_df.loc[already_own, product] = 0

print("\n[4/4] Creating submission file...")

top_products_default = ['ind_cco_fin_ult1', 'ind_recibo_ult1', 'ind_ctop_fin_ult1',
                        'ind_ecue_fin_ult1', 'ind_cno_fin_ult1', 'ind_nom_pens_ult1',
                        'ind_nomina_ult1']

recommendations = []
for idx in range(len(pred_df)):
    probs = pred_df.iloc[idx]
    top_products_list = probs.sort_values(ascending=False).head(7).index.tolist()

    if len(top_products_list) < 7 or probs[top_products_list[0]] == 0:
        top_products_list = top_products_default

    recommendations.append(' '.join(top_products_list[:7]))

    if (idx + 1) % 100000 == 0:
        print(f"   Processed {idx + 1}/{len(pred_df)} customers...")

submission = pd.DataFrame({
    'ncodpers': test_merged['ncodpers'],
    'added_products': recommendations
})

output_file = 'santander-product-recommendation/nn_temporal_ensemble_submission.csv'
submission.to_csv(output_file, index=False)

print(f"\n   Submission saved to: {output_file}")
print(f"   Total predictions: {len(submission)}")

print("\n   Sample predictions:")
print(submission.head(10))

print("\n" + "=" * 80)
print("NEURAL NETWORK TEMPORAL ENSEMBLE PREDICTION COMPLETE!")
print("=" * 80)
print(f"Created submission file: {output_file}")
print("\nNeural Network Ensemble Benefits:")
print("✓ Same proven features as XGBoost (lag + flank)")
print("✓ Temporal ensemble with recency weighting (60%)")
print("✓ Deep learning can capture non-linear patterns")
print("✓ Batch normalization for stable training")
print("=" * 80)
