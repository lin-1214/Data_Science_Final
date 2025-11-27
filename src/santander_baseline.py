import pandas as pd
import numpy as np
from collections import Counter

print("=" * 80)
print("SANTANDER PRODUCT RECOMMENDATION - NAIVE BASELINE")
print("=" * 80)

# The actual product columns (based on the competition description)
# These are the 24 products customers can have
product_cols = [
    'ind_ahor_fin_ult1',  # Saving Account
    'ind_aval_fin_ult1',  # Guarantees
    'ind_cco_fin_ult1',   # Current Accounts
    'ind_cder_fin_ult1',  # Derivada Account
    'ind_cno_fin_ult1',   # Payroll Account
    'ind_ctju_fin_ult1',  # Junior Account
    'ind_ctma_fin_ult1',  # Más particular Account
    'ind_ctop_fin_ult1',  # particular Account
    'ind_ctpp_fin_ult1',  # particular Plus Account
    'ind_deco_fin_ult1',  # Short-term deposits
    'ind_deme_fin_ult1',  # Medium-term deposits
    'ind_dela_fin_ult1',  # Long-term deposits
    'ind_ecue_fin_ult1',  # e-account
    'ind_fond_fin_ult1',  # Funds
    'ind_hip_fin_ult1',   # Mortgage
    'ind_plan_fin_ult1',  # Pensions
    'ind_pres_fin_ult1',  # Loans
    'ind_reca_fin_ult1',  # Taxes
    'ind_tjcr_fin_ult1',  # Credit Card
    'ind_valo_fin_ult1',  # Securities
    'ind_viv_fin_ult1',   # Home Account
    'ind_nomina_ult1',    # Payroll
    'ind_nom_pens_ult1',  # Pensions
    'ind_recibo_ult1'     # Direct Debit
]

print("\n[1/4] Loading training data sample to understand product popularity...")
# Load the last few months of training data
train = pd.read_csv('santander-product-recommendation/train_ver2.csv',
                     usecols=['fecha_dato', 'ncodpers'] + product_cols)

print(f"Training data shape: {train.shape}")
print(f"Date range: {train['fecha_dato'].min()} to {train['fecha_dato'].max()}")

# Get the last month of data (2016-05)
train_last_month = train[train['fecha_dato'] == '2016-05-28'].copy()
print(f"Last month (2016-05-28) has {len(train_last_month)} customer records")

# Calculate product popularity (most commonly owned products)
print("\n[2/4] Calculating product popularity...")
product_counts = {}
for col in product_cols:
    # Convert to numeric, treating non-numeric as 0
    train_last_month[col] = pd.to_numeric(train_last_month[col], errors='coerce').fillna(0).astype(int)
    product_counts[col] = train_last_month[col].sum()

# Sort products by popularity
sorted_products = sorted(product_counts.items(), key=lambda x: x[1], reverse=True)

print("\nTop 10 Most Popular Products:")
for i, (product, count) in enumerate(sorted_products[:10], 1):
    pct = (count / len(train_last_month)) * 100
    print(f"{i:2d}. {product:25s}: {count:8d} customers ({pct:5.2f}%)")

print("\n[3/4] Creating naive baseline submission...")
print("Strategy: Recommend top 7 most popular products for all customers")

# Get top 7 products
top_7_products = [p[0] for p in sorted_products[:7]]
recommendation = ' '.join(top_7_products)
print(f"\nRecommendation for all customers: {recommendation}")

# Load test data
test = pd.read_csv('santander-product-recommendation/test_ver2.csv', usecols=['ncodpers'])
print(f"\nTest data has {len(test)} customers to predict for")

# Create submission
submission = pd.DataFrame({
    'ncodpers': test['ncodpers'],
    'added_products': recommendation
})

output_file = 'santander-product-recommendation/naive_baseline_submission.csv'
submission.to_csv(output_file, index=False)

print(f"\n[4/4] Submission file created: {output_file}")
print(f"Total predictions: {len(submission)}")
print("\n" + "=" * 80)
print("DONE! You can now submit this file to Kaggle.")
print("=" * 80)
print("\nThis naive baseline simply recommends the 7 most popular products")
print("to all customers, regardless of their individual characteristics.")
print("\nExpected performance: This will give you a baseline score to improve upon.")
