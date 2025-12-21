# Santander Product Recommendation

Machine learning solution for the [Santander Product Recommendation Kaggle Competition (2016)](https://www.kaggle.com/c/santander-product-recommendation).

## Overview

This project predicts which products customers will purchase based on their historical banking data with Santander Bank. The goal is to recommend additional products to existing customers by analyzing their previous product ownership and demographic information.

## Dataset

- **Training data**: 13.6M records from 2015-01-28 to 2016-05-28 (17 months)
- **Test data**: 929,615 customers from 2016-06-28
- **Products**: 24 banking products (savings accounts, credit cards, mortgages, etc.)
- **Task**: Predict which NEW products customers will add in the next month
- **Evaluation Metric**: MAP@7 (Mean Average Precision at 7)

### Key Challenge

This is a highly imbalanced problem - customers add very few products per month (average < 0.04 products per customer).

## Project Structure

```
.
├── src/
│   ├── santander_baseline.py                  # Naive baseline (top-7 popular products)
│   ├── data_inspection.py                     # Data exploration and analysis
│   ├── train_xgboost_temporal_ensemble.py     # XGBoost with temporal ensemble + lag/flank features
│   ├── predict_xgboost_temporal_ensemble.py   # Generate XGBoost temporal ensemble predictions
│   ├── train_xgboost_baseline.py              # XGBoost baseline (no lag/flank/temporal)
│   ├── predict_xgboost_baseline.py            # Generate XGBoost baseline predictions
│   ├── train_nn_temporal_ensemble.py          # Neural network with temporal ensemble + lag/flank features
│   ├── predict_nn_temporal_ensemble.py        # Generate NN temporal ensemble predictions
│   ├── train_nn_baseline.py                   # Neural network baseline (no lag/flank/temporal)
│   └── predict_nn_baseline.py                 # Generate NN baseline predictions
├── zip/
│   ├── train_xgboost.py                       # Enhanced XGBoost (5 windows, 6 month pairs)
│   ├── predict_xgboost.py                     # Enhanced XGBoost predictions
│   ├── train_xgboost_baseline.py              # XGBoost baseline for comparison
│   ├── predict_xgboost_baseline.py            # XGBoost baseline predictions
│   ├── train_nn.py                            # Enhanced NN (5 windows, 6 month pairs)
│   ├── predict_nn.py                          # Enhanced NN predictions
│   └── requirements.txt                       # Dependencies for enhanced models
├── pkl/
│   ├── models_xgboost_temporal_ensemble.pkl   # XGBoost temporal ensemble models
│   ├── models_xgboost_baseline.pkl            # XGBoost baseline models
│   ├── models_nn_temporal_ensemble.pkl        # NN temporal ensemble models
│   └── models_nn_baseline.pkl                 # NN baseline models
├── santander-product-recommendation/
│   ├── train_ver2.csv                         # Training data (NOT in Git - 2.1GB)
│   ├── test_ver2.csv                          # Test data (NOT in Git - 105MB)
│   └── sample_submission.csv                  # Sample submission format (NOT in Git)
└── README.md
```

**Note**: Large CSV files (train_ver2.csv, test_ver2.csv, submission files) are excluded from Git tracking. Download them from the [Kaggle competition page](https://www.kaggle.com/c/santander-product-recommendation/data).

## Models Overview

### 1. Naive Baseline

**Strategy**: Recommend the top 7 most popular products to all customers.

**Run**:
```bash
python src/santander_baseline.py
```

**Expected Performance**: Very low (serves as baseline for comparison)

---

### 2. XGBoost Baseline (No Feature Engineering)

**Strategy**: Train 24 independent XGBoost binary classifiers using only basic demographic features and current product ownership.

**Features**:
- Demographics: age, antiguedad, renta, sexo, cod_prov, segmento
- Current products: 24 product indicators
- Total products owned
- **NO lag features** (historical product ownership)
- **NO flank features** (product addition/drop detection)
- **NO temporal ensemble** (single time window)

**Training**:
```bash
python src/train_xgboost_baseline.py
```

**Prediction**:
```bash
python src/predict_xgboost_baseline.py
```

**Expected Performance**: Low baseline (~0.016 MAP@7)

---

### 3. XGBoost Temporal Ensemble (Full Feature Engineering) ⭐ RECOMMENDED

**Strategy**: Advanced XGBoost with temporal ensemble, lag features, and flank features.

**Key Innovations**:

1. **Lag Features**: Product ownership at t-1, t-2, t-3 months
2. **Flank Features**:
   - Positive flanks: Product additions (0→1 transitions)
   - Negative flanks: Product drops (1→0 transitions)
   - Flank counts across multiple time periods
3. **Temporal Ensemble**:
   - 3 temporal windows (early, mid, recent)
   - 4 month pairs per window
   - Recency weighting (0.15, 0.25, 0.60)

**Features** (100+ total):
- Demographics (8 features)
- Current products (24 features)
- Lag features: product ownership at t-1, t-2, t-3 (72 features)
- Flank features: positive/negative flanks + counts (48+ features)
- Aggregate features: total_products, total_products_lag1/2/3, total_pos/neg_flanks

**Model Details**:
- Algorithm: XGBoost with gradient boosting
- Number of models: 24 (one per product)
- max_depth: 5
- eta: 0.1
- num_boost_round: 100
- Class imbalance: scale_pos_weight (dynamic per product)

**Training**:
```bash
python src/train_xgboost_temporal_ensemble.py
```

**Prediction**:
```bash
python src/predict_xgboost_temporal_ensemble.py
```

**Expected Performance**: Strong (~0.027 MAP@7) - **67% improvement over baseline**

---

### 4. Neural Network Baseline (No Feature Engineering)

**Strategy**: Deep learning baseline using only basic features.

**Architecture**:
- Input layer → 128 neurons (BatchNorm + ReLU + Dropout 0.1)
- Hidden layer → 64 neurons (BatchNorm + ReLU + Dropout 0.1)
- Output layer → 1 neuron (logits)

**Training Setup**:
- Loss: Focal Loss (alpha=0.25, gamma=2.0)
- Optimizer: Adam (lr=0.001)
- Batch size: 1024
- Epochs: 15 per product
- Device: GPU (CUDA) if available

**Features**: Same as XGBoost baseline (no lag/flank/temporal)

**Training**:
```bash
python src/train_nn_baseline.py
```

**Prediction**:
```bash
python src/predict_nn_baseline.py
```

**Expected Performance**: Similar to XGBoost baseline

---

### 5. Neural Network Temporal Ensemble ⭐ EXPERIMENTAL

**Strategy**: Deep learning with same feature engineering as XGBoost temporal ensemble.

**Architecture**: Same as NN baseline (128→64→1)

**Features**: Same as XGBoost temporal ensemble (100+ features with lag/flank/temporal)

**Training Setup**: Same as NN baseline but with temporal ensemble

**Training**:
```bash
python src/train_nn_temporal_ensemble.py
```

**Prediction**:
```bash
python src/predict_nn_temporal_ensemble.py
```

**Expected Performance**: Comparable to XGBoost temporal ensemble

---

## Enhanced Models (zip/ directory) - For Better Hardware

The `zip/` directory contains enhanced versions designed for systems with 50-60GB RAM:

**Enhanced Features**:
- 5 temporal windows (vs 3 in src/)
- 6 month pairs per window (vs 4 in src/)
- Weights: 0.10, 0.15, 0.20, 0.25, 0.30 (more balanced)
- Total: 28 training month pairs (vs 12 in src/)
- XGBoost max_depth: 7 (vs 5 in src/)

**Temporal Coverage**:
- very_early: Jan 2015 - Apr 2015 (weight=0.10)
- early: Feb 2015 - Jul 2015 (weight=0.15)
- mid: May 2015 - Oct 2015 (weight=0.20)
- recent: Aug 2015 - Jan 2016 (weight=0.25)
- very_recent: Nov 2015 - Apr 2016 (weight=0.30)

**Files**:
- `train_xgboost.py` / `predict_xgboost.py` - Enhanced XGBoost
- `train_nn.py` / `predict_nn.py` - Enhanced Neural Network
- `train_xgboost_baseline.py` / `predict_xgboost_baseline.py` - Baseline for comparison

**Expected Performance**: Higher than src/ models due to more training data

---

## Installation

### Requirements

```bash
pip install pandas numpy scikit-learn xgboost torch tqdm
```

Or use the requirements file:
```bash
pip install -r requirements.txt
```

### Download Data

1. Visit the [Kaggle competition page](https://www.kaggle.com/c/santander-product-recommendation/data)
2. Download `train_ver2.csv` and `test_ver2.csv`
3. Place them in `santander-product-recommendation/` directory

---

## Quick Start

### Option 1: Best Performance (Recommended)

Train and predict with XGBoost temporal ensemble:

```bash
# Train (takes ~2-3 hours)
python src/train_xgboost_temporal_ensemble.py

# Predict
python src/predict_xgboost_temporal_ensemble.py

# Submit: santander-product-recommendation/xgboost_temporal_ensemble_submission.csv
```

### Option 2: Baseline Comparison

Train baseline to measure feature engineering impact:

```bash
# Train XGBoost baseline
python src/train_xgboost_baseline.py

# Predict
python src/predict_xgboost_baseline.py

# Compare MAP@7 scores
```

### Option 3: Neural Network

```bash
# Train NN temporal ensemble (requires GPU for best performance)
python src/train_nn_temporal_ensemble.py

# Predict
python src/predict_nn_temporal_ensemble.py
```

---

## Performance Comparison

| Model | Features | MAP@7 | Improvement |
|-------|----------|-------|-------------|
| Naive Baseline | Popular products | ~0.010 | - |
| XGBoost Baseline | Demographics only | ~0.016 | +60% |
| **XGBoost Temporal Ensemble** | Lag + Flank + Temporal | **~0.027** | **+67% vs baseline** |
| NN Baseline | Demographics only | ~0.016 | Similar to XGBoost baseline |
| NN Temporal Ensemble | Lag + Flank + Temporal | ~0.027 | Similar to XGBoost temporal |

**Key Insight**: Feature engineering (lag + flank) and temporal ensembling provide a 67% performance boost, showing that domain-aware features matter more than model complexity alone.

---

## Key Features Explained

### Lag Features
Product ownership history at previous time steps:
- `product_lag1`: Did customer own product last month?
- `product_lag2`: Did customer own product 2 months ago?
- `product_lag3`: Did customer own product 3 months ago?

### Flank Features
Detection of product additions and drops:
- **Positive flank**: Customer added product (0→1 transition)
- **Negative flank**: Customer dropped product (1→0 transition)
- **Flank counts**: Number of additions/drops across time periods

### Temporal Ensemble
Multiple models trained on different time windows:
- Captures both stable patterns and recent trends
- Recency weighting: recent models get higher weights
- Ensemble diversity: models see different temporal contexts

---

## Evaluation Metric

**MAP@7 (Mean Average Precision at 7)**:

$$\text{MAP@7} = \frac{1}{|U|} \sum_{i \in U} \frac{1}{\min(m_i, 7)} \sum_{k=1}^{7} P(k) \cdot \text{rel}(k)$$

where:
- $U$ = set of all customers
- $m_i$ = number of new products actually added by customer $i$
- $P(k)$ = precision at position $k$
- $\text{rel}(k)$ = 1 if item at rank $k$ is relevant, else 0

**Interpretation**: Rewards both accuracy (recommending products that are purchased) and ranking quality (placing relevant products higher).

---

## File Size Notes

Large files are excluded from Git tracking but required for training:

- `train_ver2.csv`: 2.1 GB
- `test_ver2.csv`: 105 MB
- Submission files: ~114 MB each
- Model files (.pkl): ~50-200 MB each

These files are listed in `.gitignore` and must be downloaded from Kaggle.

---

## License

This is a project for the Santander Product Recommendation Kaggle Competition (2016).

## Acknowledgments

- Kaggle for hosting the competition
- Santander Bank for providing the dataset
