import pandas as pd
import numpy as np

print("=" * 80)
print("EXPLORING DATA FOR TRAINING MODEL")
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

print("\n1. Understanding the prediction task...")
print("   - We need to predict which NEW products customers will ADD")
print("   - This means: products they DON'T have in month T but WILL have in month T+1")

# Load last 2 months to understand the task
print("\n2. Loading last 2 months of training data...")
train = pd.read_csv('santander-product-recommendation/train_ver2.csv')

# Get unique dates
dates = sorted(train['fecha_dato'].unique())
print(f"\n   Available dates: {len(dates)} months")
print(f"   First: {dates[0]}, Last: {dates[-1]}")

# Use second-to-last month as features, last month as target
month_t = dates[-2]  # 2016-04-28
month_t1 = dates[-1]  # 2016-05-28

print(f"\n3. Creating training example:")
print(f"   Month T (features): {month_t}")
print(f"   Month T+1 (target): {month_t1}")

data_t = train[train['fecha_dato'] == month_t].copy()
data_t1 = train[train['fecha_dato'] == month_t1].copy()

print(f"\n   Customers in month T: {len(data_t)}")
print(f"   Customers in month T+1: {len(data_t1)}")

# Merge to find same customers in both months
merged = data_t.merge(data_t1, on='ncodpers', suffixes=('_t', '_t1'), how='inner')
print(f"   Customers in BOTH months: {len(merged)}")

# Calculate new products added
print("\n4. Analyzing new product additions...")
new_product_counts = {}

for col in product_cols:
    col_t = col + '_t'
    col_t1 = col + '_t1'

    # Convert to numeric
    merged[col_t] = pd.to_numeric(merged[col_t], errors='coerce').fillna(0).astype(int)
    merged[col_t1] = pd.to_numeric(merged[col_t1], errors='coerce').fillna(0).astype(int)

    # New product = didn't have it in T but have it in T+1
    new_products = ((merged[col_t] == 0) & (merged[col_t1] == 1)).sum()
    new_product_counts[col] = new_products

sorted_new = sorted(new_product_counts.items(), key=lambda x: x[1], reverse=True)

print("\n   Top 10 products customers ADDED:")
total_additions = sum(new_product_counts.values())
for i, (product, count) in enumerate(sorted_new[:10], 1):
    pct = (count / total_additions) * 100 if total_additions > 0 else 0
    print(f"   {i:2d}. {product:25s}: {count:6d} additions ({pct:5.2f}%)")

print(f"\n   Total new product additions: {total_additions}")
print(f"   Average products added per customer: {total_additions / len(merged):.3f}")

# Check feature columns
print("\n5. Available feature columns:")
feature_cols = [col for col in train.columns if col not in product_cols
                and col not in ['fecha_dato', 'ncodpers']]
print(f"   Total: {len(feature_cols)} features")
print(f"   Features: {feature_cols}")

# Check data types and missing values
print("\n6. Data quality check (sample of 10k rows):")
sample = train.sample(min(10000, len(train)))
print("\n   Missing value percentages:")
missing = (sample.isnull().sum() / len(sample) * 100).sort_values(ascending=False)
print(missing[missing > 0].head(10))

print("\n" + "=" * 80)
print("KEY INSIGHTS FOR MODEL:")
print("=" * 80)
print("1. We have ~900k customers per month")
print("2. Each customer adds very few products per month (avg < 0.1)")
print("3. This is a HIGHLY IMBALANCED problem")
print("4. We have demographic features (age, sex, location, income, etc.)")
print("5. We have previous product ownership as features")
print("\nRECOMMENDED APPROACH:")
print("- Use product ownership in month T as features")
print("- Use customer demographics as features")
print("- Predict probability of adding each product in month T+1")
print("- Train 24 binary classifiers (one per product)")
print("- Rank products by predicted probability and recommend top 7")
print("=" * 80)
