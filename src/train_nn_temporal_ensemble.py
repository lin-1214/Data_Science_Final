import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
import pickle
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("SANTANDER - NEURAL NETWORK TEMPORAL ENSEMBLE")
print("=" * 80)
print("\nKey approach:")
print("1. Train separate NN models on different time periods")
print("2. More recent models get higher weight")
print("3. Each model captures different patterns over time")
print("4. Same features as XGBoost: lag + flank features")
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

    return df

class ProductDataset(Dataset):
    """Dataset for product recommendation"""
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

class FocalLoss(nn.Module):
    """Focal loss for handling extreme class imbalance"""
    def __init__(self, alpha=0.25, gamma=2.0):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        bce_loss = nn.functional.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-bce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss
        return focal_loss.mean()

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

            nn.Linear(64, 1)  # No sigmoid! BCEWithLogitsLoss applies it internally
        )

    def forward(self, x):
        return self.network(x).squeeze()

print("\n[1/4] Loading training data...")
train = pd.read_csv('santander-product-recommendation/train_ver2.csv', dtype={'ncodpers': int})
dates = sorted(train['fecha_dato'].unique())
print(f"   Available dates: {len(dates)} months")

# Define temporal windows (same as XGBoost)
temporal_windows = [
    {
        'name': 'early',
        'months': list(range(len(dates) - 13, len(dates) - 9)),
        'weight': 0.15
    },
    {
        'name': 'mid',
        'months': list(range(len(dates) - 9, len(dates) - 5)),
        'weight': 0.25
    },
    {
        'name': 'recent',
        'months': list(range(len(dates) - 5, len(dates) - 1)),
        'weight': 0.60
    }
]

print(f"\n[2/4] Training {len(temporal_windows)} temporal models...")

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"   Using device: {device}")

if torch.cuda.is_available():
    print(f"   GPU: {torch.cuda.get_device_name(0)}")
    print(f"   Total GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")

# Load existing checkpoint if available
checkpoint_path = 'pkl/nn_checkpoint.pkl'
all_models = {}
completed_windows = set()

try:
    with open(checkpoint_path, 'rb') as f:
        checkpoint = pickle.load(f)
        all_models = checkpoint['all_models']
        completed_windows = checkpoint['completed_windows']
        print(f"\n   ✓ Resumed from checkpoint: {len(completed_windows)} windows already completed")
        for window_name in completed_windows:
            n_models = len(all_models[window_name]['models'])
            print(f"     {window_name}: {n_models} models (loaded)")
except FileNotFoundError:
    print("\n   No checkpoint found, starting from scratch")

for window_idx, window in enumerate(temporal_windows):
    # Skip if already completed
    if window['name'] in completed_windows:
        print(f"\n   Skipping {window['name']} (already completed)")
        continue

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

    print(f"   Total features: {len(feature_cols)}")

    # Train models for each product
    window_models = {}
    window_scalers = {}

    for product in product_cols:
        product_next = product + '_next'

        if product_next not in train_data.columns:
            continue

        current = train_data[product].values
        next_month = train_data[product_next].values
        y = ((current == 0) & (next_month == 1)).astype(np.float32)

        n_pos = y.sum()

        if n_pos < 10:
            print(f"   Skipping {product}: only {n_pos} positive(s)")
            continue

        print(f"   [{len(window_models)+1}] Training {product} (positives: {n_pos:,})")

        X = train_data[feature_cols].values

        # Normalize features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        X_train, X_val, y_train, y_val = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42
        )

        # Create data loaders
        train_dataset = ProductDataset(X_train, y_train)
        val_dataset = ProductDataset(X_val, y_val)

        # Larger batch size works better with focal loss
        train_loader = DataLoader(train_dataset, batch_size=2048, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=4096, shuffle=False)

        # Create model
        model = ProductNN(len(feature_cols)).to(device)

        # Use focal loss for extreme class imbalance
        criterion = FocalLoss(alpha=0.25, gamma=2.0)
        optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)

        # Training
        best_val_loss = float('inf')
        patience = 0
        max_patience = 7

        for epoch in range(15):
            model.train()
            train_loss = 0

            # Training loop with progress bar
            pbar = tqdm(train_loader, desc=f"      Epoch {epoch+1:2d} [Train]", leave=False)
            for batch_X, batch_y in pbar:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)

                optimizer.zero_grad()
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()

                # Gradient clipping to prevent exploding gradients
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

                optimizer.step()

                train_loss += loss.item()

                # Update progress bar with GPU memory if available
                if torch.cuda.is_available():
                    gpu_mem = torch.cuda.memory_allocated() / 1024**3
                    pbar.set_postfix({'loss': f'{loss.item():.4f}', 'GPU': f'{gpu_mem:.2f}GB'})
                else:
                    pbar.set_postfix({'loss': f'{loss.item():.4f}'})

            # Validation
            model.eval()
            val_loss = 0
            with torch.no_grad():
                for batch_X, batch_y in val_loader:
                    batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                    outputs = model(batch_X)
                    loss = criterion(outputs, batch_y)
                    val_loss += loss.item()

            train_loss /= len(train_loader)
            val_loss /= len(val_loader)

            scheduler.step(val_loss)

            if (epoch + 1) % 5 == 0:
                if torch.cuda.is_available():
                    gpu_mem = torch.cuda.memory_allocated() / 1024**3
                    print(f"      Epoch {epoch+1:2d}: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}, GPU={gpu_mem:.2f}GB")
                else:
                    print(f"      Epoch {epoch+1:2d}: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience = 0
                best_model_state = model.state_dict().copy()
            else:
                patience += 1
                if patience >= max_patience:
                    print(f"      Early stopping at epoch {epoch+1}")
                    break

        # Load best model
        model.load_state_dict(best_model_state)
        model.eval()

        window_models[product] = model.cpu()
        window_scalers[product] = scaler

    all_models[window['name']] = {
        'models': window_models,
        'scalers': window_scalers,
        'weight': window['weight'],
        'feature_cols': feature_cols
    }

    print(f"\n   ✓ Trained {len(window_models)} models for {window['name']} period")

    # Save checkpoint after completing this window
    completed_windows.add(window['name'])
    print(f"   Saving checkpoint...")
    with open(checkpoint_path, 'wb') as f:
        pickle.dump({
            'all_models': all_models,
            'completed_windows': completed_windows
        }, f)
    print(f"   ✓ Checkpoint saved to {checkpoint_path}")

print("\n[3/4] Saving final temporal ensemble...")
with open('pkl/models_nn_temporal_ensemble.pkl', 'wb') as f:
    pickle.dump({
        'temporal_models': all_models,
        'product_cols': product_cols
    }, f)

print("   Models saved to: pkl/models_nn_temporal_ensemble.pkl")

# Clean up checkpoint file
import os
if os.path.exists(checkpoint_path):
    os.remove(checkpoint_path)
    print("   Checkpoint cleaned up")

print("\n" + "=" * 80)
print("TEMPORAL ENSEMBLE TRAINING COMPLETE!")
print("=" * 80)
print(f"Trained {len(temporal_windows)} temporal windows")
for window in temporal_windows:
    n_models = len(all_models[window['name']]['models'])
    print(f"  {window['name']:10s}: {n_models} models, weight={window['weight']:.2f}")
print("\nNext: Run predict_nn_temporal_ensemble.py")
print("=" * 80)
