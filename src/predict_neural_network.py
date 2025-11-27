import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("GENERATING PREDICTIONS - DEEP NEURAL NETWORK")
print("=" * 80)

# Check for GPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"\nUsing device: {device}")

# Product columns
product_cols = [
    'ind_ahor_fin_ult1', 'ind_aval_fin_ult1', 'ind_cco_fin_ult1', 'ind_cder_fin_ult1',
    'ind_cno_fin_ult1', 'ind_ctju_fin_ult1', 'ind_ctma_fin_ult1', 'ind_ctop_fin_ult1',
    'ind_ctpp_fin_ult1', 'ind_deco_fin_ult1', 'ind_deme_fin_ult1', 'ind_dela_fin_ult1',
    'ind_ecue_fin_ult1', 'ind_fond_fin_ult1', 'ind_hip_fin_ult1', 'ind_plan_fin_ult1',
    'ind_pres_fin_ult1', 'ind_reca_fin_ult1', 'ind_tjcr_fin_ult1', 'ind_valo_fin_ult1',
    'ind_viv_fin_ult1', 'ind_nomina_ult1', 'ind_nom_pens_ult1', 'ind_recibo_ult1'
]

class ProductDataset(Dataset):
    """Custom Dataset for product recommendations"""
    def __init__(self, X_numeric, X_categorical):
        self.X_numeric = torch.FloatTensor(X_numeric)
        self.X_categorical = torch.LongTensor(X_categorical)

    def __len__(self):
        return len(self.X_numeric)

    def __getitem__(self, idx):
        return self.X_numeric[idx], self.X_categorical[idx]

class DeepRecommenderNet(nn.Module):
    """Deep Neural Network with Embeddings for Product Recommendation"""
    def __init__(self, n_numeric_features, embedding_dims, n_outputs=1):
        super(DeepRecommenderNet, self).__init__()

        # Embedding layers for categorical features
        self.province_embedding = nn.Embedding(53, embedding_dims['province'])
        self.segment_embedding = nn.Embedding(4, embedding_dims['segment'])
        self.age_group_embedding = nn.Embedding(6, embedding_dims['age_group'])

        # Calculate total input size
        total_embedding_size = sum(embedding_dims.values())
        total_input_size = n_numeric_features + total_embedding_size

        # Deep neural network layers
        self.bn_input = nn.BatchNorm1d(total_input_size)

        self.fc1 = nn.Linear(total_input_size, 256)
        self.bn1 = nn.BatchNorm1d(256)
        self.dropout1 = nn.Dropout(0.3)

        self.fc2 = nn.Linear(256, 128)
        self.bn2 = nn.BatchNorm1d(128)
        self.dropout2 = nn.Dropout(0.3)

        self.fc3 = nn.Linear(128, 64)
        self.bn3 = nn.BatchNorm1d(64)
        self.dropout3 = nn.Dropout(0.2)

        self.fc4 = nn.Linear(64, 32)
        self.bn4 = nn.BatchNorm1d(32)

        self.output = nn.Linear(32, n_outputs)

        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x_numeric, x_categorical):
        # Extract categorical features
        province = x_categorical[:, 0]
        segment = x_categorical[:, 1]
        age_group = x_categorical[:, 2]

        # Get embeddings
        province_emb = self.province_embedding(province)
        segment_emb = self.segment_embedding(segment)
        age_group_emb = self.age_group_embedding(age_group)

        # Concatenate numeric and embedded features
        x = torch.cat([x_numeric, province_emb, segment_emb, age_group_emb], dim=1)

        # Pass through network
        x = self.bn_input(x)

        x = self.fc1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.dropout1(x)

        x = self.fc2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.dropout2(x)

        x = self.fc3(x)
        x = self.bn3(x)
        x = self.relu(x)
        x = self.dropout3(x)

        x = self.fc4(x)
        x = self.bn4(x)
        x = self.relu(x)

        x = self.output(x)
        x = self.sigmoid(x)

        return x

def prepare_features(df):
    """Prepare features with lag features - must match training exactly"""
    df = df.copy()

    # Convert product columns to numeric (current and lags)
    for col in product_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype(int)
        # Convert lag columns
        for lag in ['_lag1', '_lag2', '_lag3']:
            lag_col = col + lag
            if lag_col in df.columns:
                df[lag_col] = pd.to_numeric(df[lag_col], errors='coerce').fillna(0).astype(int)

    # Clean numeric features
    df['age'] = pd.to_numeric(df['age'], errors='coerce').fillna(40).clip(18, 100)
    df['antiguedad'] = pd.to_numeric(df['antiguedad'], errors='coerce').fillna(0).clip(0, 1000)
    df['renta'] = pd.to_numeric(df['renta'], errors='coerce').fillna(101850)
    df['ind_nuevo'] = pd.to_numeric(df['ind_nuevo'], errors='coerce').fillna(0).astype(int)
    df['ind_actividad_cliente'] = pd.to_numeric(df['ind_actividad_cliente'], errors='coerce').fillna(0).astype(int)

    # Normalize numeric features
    df['age_normalized'] = (df['age'] - 40) / 20
    df['antiguedad_normalized'] = np.log1p(df['antiguedad']) / 5
    df['renta_normalized'] = np.log1p(df['renta']) / 10

    # Categorical features
    df['sexo'] = df['sexo'].map({'H': 1, 'V': 0}).fillna(0).astype(int)
    df['cod_prov'] = pd.to_numeric(df['cod_prov'], errors='coerce').fillna(0).astype(int).clip(0, 52)

    segment_map = {'01 - TOP': 3, '02 - PARTICULARES': 2, '03 - UNIVERSITARIO': 1}
    df['segmento_encoded'] = df['segmento'].map(segment_map).fillna(0).astype(int)

    # Age groups
    df['age_group'] = pd.cut(df['age'], bins=[0, 25, 35, 45, 55, 65, 100],
                              labels=[0, 1, 2, 3, 4, 5]).astype(int)

    # Product features
    df['total_products'] = df[product_cols].sum(axis=1)
    df['total_products_normalized'] = df['total_products'] / 10

    # RICH LAG FEATURES (from 2nd place solution) - MUST MATCH TRAINING!
    print("   Creating rich lag features for prediction...")
    for product in product_cols:
        lag1 = product + '_lag1'
        lag2 = product + '_lag2'
        lag3 = product + '_lag3'

        if lag1 in df.columns:
            # Positive flank: product added (0->1)
            df[product + '_pos_flank_lag1'] = ((df[lag1] == 0) & (df[product] == 1)).astype(int)

            # Negative flank: product dropped (1->0)
            df[product + '_neg_flank_lag1'] = ((df[lag1] == 1) & (df[product] == 0)).astype(int)

            # Count of positive flanks across all 3 lags
            pos_flanks = 0
            neg_flanks = 0

            if lag2 in df.columns:
                pos_flanks += ((df[lag2] == 0) & (df[lag1] == 1)).astype(int)
                neg_flanks += ((df[lag2] == 1) & (df[lag1] == 0)).astype(int)

            if lag3 in df.columns:
                pos_flanks += ((df[lag3] == 0) & (df[lag2] == 1)).astype(int)
                neg_flanks += ((df[lag3] == 1) & (df[lag2] == 0)).astype(int)

            df[product + '_total_pos_flanks'] = pos_flanks
            df[product + '_total_neg_flanks'] = neg_flanks

            # Months since last positive flank
            df[product + '_months_since_pos'] = 0
            if lag2 in df.columns:
                df.loc[(df[lag2] == 0) & (df[lag1] == 1), product + '_months_since_pos'] = 1
            if lag3 in df.columns:
                df.loc[(df[lag3] == 0) & (df[lag2] == 1), product + '_months_since_pos'] = 2

            # Months since last negative flank
            df[product + '_months_since_neg'] = 0
            if lag2 in df.columns:
                df.loc[(df[lag2] == 1) & (df[lag1] == 0), product + '_months_since_neg'] = 1
            if lag3 in df.columns:
                df.loc[(df[lag3] == 1) & (df[lag2] == 0), product + '_months_since_neg'] = 2

    # Aggregate features: total positive/negative flanks across ALL products
    df['total_pos_flanks_all'] = 0
    df['total_neg_flanks_all'] = 0

    for product in product_cols:
        if product + '_total_pos_flanks' in df.columns:
            df['total_pos_flanks_all'] += df[product + '_total_pos_flanks']
            df['total_neg_flanks_all'] += df[product + '_total_neg_flanks']

    # Aggregate lag features: total products over time
    lag1_products = [c + '_lag1' for c in product_cols if c + '_lag1' in df.columns]
    lag2_products = [c + '_lag2' for c in product_cols if c + '_lag2' in df.columns]
    lag3_products = [c + '_lag3' for c in product_cols if c + '_lag3' in df.columns]

    if lag1_products:
        df['total_products_lag1'] = df[lag1_products].sum(axis=1)
        df['total_products_lag1_normalized'] = df['total_products_lag1'] / 10

    if lag2_products:
        df['total_products_lag2'] = df[lag2_products].sum(axis=1)
        df['total_products_lag2_normalized'] = df['total_products_lag2'] / 10

    if lag3_products:
        df['total_products_lag3'] = df[lag3_products].sum(axis=1)
        df['total_products_lag3_normalized'] = df['total_products_lag3'] / 10

    return df

print("\n[1/4] Loading trained neural network models...")
checkpoint = torch.load('pkl/models_neural_network.pt', map_location=device, weights_only=False)

models = checkpoint['models']
numeric_features = checkpoint['numeric_features']
categorical_features = checkpoint['categorical_features']
product_cols = checkpoint['product_cols']
embedding_dims = checkpoint['embedding_dims']
trainable_products = checkpoint.get('trainable_products', list(models.keys()))

print(f"   Loaded {len(models)} neural network models")
print(f"   Products: {trainable_products}")

print("\n[2/4] Loading and preparing test data with lag features...")
test = pd.read_csv('santander-product-recommendation/test_ver2.csv',
                   dtype={'ncodpers': int})
print(f"   Test samples: {len(test)}")

print("   Loading training data for lag features...")
train = pd.read_csv('santander-product-recommendation/train_ver2.csv',
                    dtype={'ncodpers': int})

# Load last 4 months to create lag features (t-3, t-2, t-1, t)
dates = sorted(train['fecha_dato'].unique())
date_t = '2016-05-28'  # Current month (last month in training)
date_t_minus1 = dates[-2]  # 2016-04-28
date_t_minus2 = dates[-3]  # 2016-03-28
date_t_minus3 = dates[-4]  # 2016-02-28

print(f"   Loading lag data: {date_t_minus3}, {date_t_minus2}, {date_t_minus1}, {date_t}")

train_t = train[train['fecha_dato'] == date_t][['ncodpers'] + product_cols].copy()
train_t_minus1 = train[train['fecha_dato'] == date_t_minus1][['ncodpers'] + product_cols].copy()
train_t_minus2 = train[train['fecha_dato'] == date_t_minus2][['ncodpers'] + product_cols].copy()
train_t_minus3 = train[train['fecha_dato'] == date_t_minus3][['ncodpers'] + product_cols].copy()

# Merge test with current products and lag features
test_merged = test.merge(train_t, on='ncodpers', how='left', suffixes=('', ''))
test_merged = test_merged.merge(train_t_minus1, on='ncodpers', how='left', suffixes=('', '_lag1'))
test_merged = test_merged.merge(train_t_minus2, on='ncodpers', how='left', suffixes=('', '_lag2'))
test_merged = test_merged.merge(train_t_minus3, on='ncodpers', how='left', suffixes=('', '_lag3'))

# Fill missing values with 0 (new customers)
for col in product_cols:
    if col not in test_merged.columns:
        test_merged[col] = 0
    else:
        test_merged[col] = test_merged[col].fillna(0)

    # Fill lag columns
    for lag in ['_lag1', '_lag2', '_lag3']:
        lag_col = col + lag
        if lag_col in test_merged.columns:
            test_merged[lag_col] = test_merged[lag_col].fillna(0)

print(f"   Merged test samples with lag features: {len(test_merged)}")

# Apply feature engineering
print("   Applying feature engineering...")
test_merged = prepare_features(test_merged)

X_numeric = test_merged[numeric_features].values
X_categorical = test_merged[categorical_features].values

print(f"   Test numeric features: {X_numeric.shape}")
print(f"   Test categorical features: {X_categorical.shape}")

print("\n[3/4] Generating predictions with neural networks...")

# Create dataset and dataloader
test_dataset = ProductDataset(X_numeric, X_categorical)
test_loader = DataLoader(test_dataset, batch_size=4096, shuffle=False, num_workers=0)

predictions = {}

for product in tqdm(models.keys(), desc="Predicting products"):
    model = models[product].to(device)
    model.eval()

    all_preds = []

    with torch.no_grad():
        for batch_numeric, batch_categorical in test_loader:
            batch_numeric = batch_numeric.to(device)
            batch_categorical = batch_categorical.to(device)

            outputs = model(batch_numeric, batch_categorical)
            all_preds.append(outputs.cpu().numpy())

    predictions[product] = np.concatenate(all_preds).flatten()

# Create predictions dataframe
pred_df = pd.DataFrame(predictions)

# Filter out products customers already own
print("\n   Filtering out products customers already own...")
for product in pred_df.columns:
    already_own = test_merged[product].values == 1
    pred_df.loc[already_own, product] = 0

print("\n[4/4] Creating submission file...")
recommendations = []

for idx in tqdm(range(len(pred_df)), desc="Creating recommendations"):
    probs = pred_df.iloc[idx]

    # Sort products by probability (descending)
    top_products_list = probs.sort_values(ascending=False).head(7).index.tolist()

    # If we have fewer than 7 predictions with non-zero probability,
    # fill with most popular products
    if len(top_products_list) < 7 or probs[top_products_list[0]] == 0:
        top_products_list = ['ind_cco_fin_ult1', 'ind_recibo_ult1', 'ind_ctop_fin_ult1',
                            'ind_ecue_fin_ult1', 'ind_cno_fin_ult1', 'ind_nom_pens_ult1',
                            'ind_nomina_ult1']

    recommendations.append(' '.join(top_products_list[:7]))

# Create submission
submission = pd.DataFrame({
    'ncodpers': test_merged['ncodpers'],
    'added_products': recommendations
})

output_file = 'santander-product-recommendation/neural_network_submission.csv'
submission.to_csv(output_file, index=False)

print(f"\n   Submission saved to: {output_file}")
print(f"   Total predictions: {len(submission)}")

# Sample some predictions
print("\n   Sample predictions:")
print(submission.head(10))

print("\n" + "=" * 80)
print("NEURAL NETWORK PREDICTION WITH LAG FEATURES COMPLETE!")
print("=" * 80)
print(f"Created submission file: {output_file}")
print("\nThis deep learning model uses:")
print("- Deep feedforward neural network (256→128→64→32 neurons)")
print("- Embedding layers for categorical features (province, segment, age)")
print("- Batch normalization and dropout for regularization")
print("- LAG FEATURES: Product ownership history from t-1, t-2, t-3 months")
print("- MOMENTUM FEATURES: Product addition/removal patterns")
print("- Learns complex temporal and non-linear patterns")
print("\nExpected improvement: +0.003 to +0.005 MAP@7 (from 0.02342 to ~0.0264-0.0284)")
print("=" * 80)
