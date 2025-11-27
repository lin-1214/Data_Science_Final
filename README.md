# Santander Product Recommendation

Machine learning solution for the [Santander Product Recommendation Kaggle Competition (2016)](https://www.kaggle.com/c/santander-product-recommendation).

## Overview

This project predicts which products customers will purchase based on their historical banking data with Santander Bank. The goal is to recommend additional products to existing customers by analyzing their previous product ownership and demographic information.

## Dataset

- **Training data**: 13.6M records from 2015-01-28 to 2016-05-28
- **Test data**: 929,615 customers from 2016-06-28
- **Products**: 24 banking products (savings accounts, credit cards, mortgages, etc.)
- **Task**: Predict which NEW products customers will add in the next month

### Key Challenge

This is a highly imbalanced problem - customers add very few products per month (average < 0.04 products per customer).

## Project Structure

```
.
├── src/
│   ├── santander_baseline.py          # Naive baseline (top-7 popular products)
│   ├── data_inspection.py             # Data exploration and analysis
│   ├── train_xgboost.py               # XGBoost model training
│   ├── predict_xgboost.py             # Generate XGBoost predictions
│   ├── train_lightgbm_ensemble.py     # LightGBM ensemble training (strongest model)
│   └── predict_lightgbm_ensemble.py   # Generate LightGBM ensemble predictions
├── pkl/
│   ├── models.pkl                     # Trained XGBoost models
│   └── models_lightgbm_ensemble.pkl   # Trained LightGBM ensemble models
├── results/
│   ├── baseline_submission.csv            # Naive baseline submission
│   ├── xgboost_submission.csv             # XGBoost model submission
│   └── lightgbm_ensemble_submission.csv   # LightGBM ensemble submission (best)
├── santander-product-recommendation/
│   ├── train_ver2.csv            # Training data
│   ├── test_ver2.csv             # Test data
│   └── sample_submission.csv     # Sample submission format
└── README.md
```

## Approach

### 1. Naive Baseline

**Strategy**: Recommend the top 7 most popular products to all customers.

**Top Products**:
1. Current Accounts (60.29%)
2. Direct Debit (12.14%)
3. Particular Account (10.80%)
4. E-account (8.14%)
5. Payroll Account (7.84%)
6. Pensions (5.67%)
7. Payroll (5.19%)

**Run**:
```bash
python src/santander_baseline.py
```

### 2. ML Model (XGBoost)

**Strategy**: Train 11 XGBoost binary classifiers (one per product) to predict probability of adding each product.

**Features** (33 total):
- Current product ownership (24 features)
- Demographics: age, gender, province, income, tenure
- Derived: total products owned

**Training Data**: 2.7M customer records from 3 consecutive months

**Top Products Being Added**:
1. Direct Debit (28.35%)
2. Pensions (15.38%)
3. Payroll (15.31%)
4. Credit Card (11.85%)
5. Current Accounts (10.75%)

**Model Details**:
- Algorithm: XGBoost with imbalanced class weighting
- Number of models: 11 (one per frequently-added product)
- Features: 33
- Training samples: 2,769,147

**Key Improvements over Baseline**:
- Personalized recommendations for each customer
- Probability-based ranking
- Filters out products customers already own
- Learns from historical product addition patterns

### 3. LightGBM Ensemble (Strongest Model)

**Strategy**: Train 11 LightGBM binary classifiers with advanced feature engineering and more training data.

**Features** (46 total):
- Current product ownership (24 features)
- Basic demographics (age, gender, province, income, tenure, etc.) - 8 features
- Advanced features - 9 features:
  * Age groups (0-25, 25-35, 35-45, 45-55, 55-65, 65+)
  * Income quintiles
  * Tenure groups (0-6mo, 6-12mo, 12-24mo, 24-60mo, 60mo+)
  * Customer value (products × log(income))
  * Product category counts (savings, accounts, investments, credit)
- Interaction features - 5 features:
  * Has current account AND payroll
  * Has current account AND direct debit
  * Is new customer
  * Is young professional (age < 35 AND high income)
  * Is high-value customer (top 25% income AND 3+ products)

**Training Data**: 5.5M customer records from 6 consecutive months (2x more than XGBoost)

**Model Details**:
- Algorithm: LightGBM (faster & more accurate than XGBoost)
- Number of models: 11
- Features: 46 (40% more than basic XGBoost)
- Training samples: 5,496,700 (2x more than basic model)
- Hyperparameters: Optimized for imbalanced classification

**Key Improvements over XGBoost**:
- **2x more training data** (6 months vs 3 months)
- **40% more features** (46 vs 33) with advanced engineering
- **LightGBM algorithm** - faster training & often better accuracy
- **Product category features** - captures relationships between product types
- **Customer segmentation** - identifies high-value customers, young professionals, etc.
- **Interaction features** - learns product combinations

**Expected Performance**: This is the strongest model and should significantly outperform both the baseline and basic XGBoost.

## Usage

### Requirements

```bash
pip install -r requirements.txt
```

Or install packages individually:
```bash
pip install pandas numpy scikit-learn xgboost lightgbm
```

### 1. Explore the Data

```bash
python src/data_inspection.py
```

### 2. Train the XGBoost Model

```bash
python src/train_xgboost.py
```

This will:
- Load training data from the last 3 months
- Engineer features and create target labels
- Train 11 XGBoost models
- Save models to `pkl/models.pkl`

Training takes approximately 3-5 minutes.

### 3. Generate XGBoost Predictions

```bash
python src/predict_xgboost.py
```

### 4. Train the LightGBM Ensemble Model (Strongest)

```bash
python src/train_lightgbm_ensemble.py
```

This will:
- Load training data from the last 6 months (2x more data)
- Engineer 46 advanced features
- Train 11 LightGBM models with optimized hyperparameters
- Save models to `pkl/models_lightgbm_ensemble.pkl`

Training takes approximately 4-6 minutes.

### 5. Generate LightGBM Ensemble Predictions

```bash
python src/predict_lightgbm_ensemble.py
```

This will:
- Load trained LightGBM ensemble models
- Process test data with advanced feature engineering
- Generate personalized recommendations
- Create submission file: `santander-product-recommendation/lightgbm_ensemble_submission.csv`

### 6. Submit to Kaggle

**Recommended**: Upload `results/lightgbm_ensemble_submission.csv` for best performance.

Alternatively, you can submit:
- `results/baseline_submission.csv` - Naive baseline
- `results/xgboost_submission.csv` - Basic XGBoost model

## Results

### Submission Files

- **Naive Baseline**: `results/baseline_submission.csv`
  - Same 7 products for all customers
  - Quick baseline for comparison

- **ML Model**: `results/ml_model_submission.csv`
  - Personalized recommendations per customer
  - Up to 7 products ranked by predicted probability

### Sample Predictions

| Customer ID | Recommendations |
|-------------|-----------------|
| 15889 | ind_recibo_ult1 ind_ctop_fin_ult1 ind_ecue_fin... |
| 1170544 | ind_cno_fin_ult1 ind_recibo_ult1 ind_ecue_fin... |
| 1170545 | ind_recibo_ult1 ind_cno_fin_ult1 ind_reca_fin... |

Each customer receives different recommendations based on their profile and current product ownership.

## Evaluation Metric

The competition uses **MAP@7 (Mean Average Precision at 7)**:
- Recommends up to 7 products per customer
- Evaluates precision of predictions against actual products added

## Future Improvements

Potential enhancements to improve the model:

1. **Feature Engineering**:
   - Temporal features (product ownership duration)
   - Customer product adoption sequences
   - Interaction features between products

2. **Advanced Models**:
   - LightGBM or CatBoost for better categorical handling
   - Neural networks with embeddings
   - Collaborative filtering

3. **Model Tuning**:
   - Hyperparameter optimization
   - Cross-validation
   - Ensemble methods

4. **Data Processing**:
   - Use more historical months
   - Handle missing values more sophisticatedly
   - Product co-occurrence patterns

## License

This is a project for the Santander Product Recommendation Kaggle Competition (2016).

## Acknowledgments

- Kaggle for hosting the competition
- Santander Bank for providing the dataset
