import pyarrow.parquet as pq
import pandas as pd
import numpy as np

print("="*80)
print("INSPECTING PIPELINE 1: CROP YIELD DATASET")
print("="*80)
df_yield = pd.read_parquet('datasets/processed/crop_yield_cleaned.parquet')
print(f"Shape: {df_yield.shape}")
print("\nColumns & Types:")
for c in df_yield.columns:
    print(f"  {c:<26}: dtype={str(df_yield[c].dtype):<10}, nunique={df_yield[c].nunique():<6}, nulls={df_yield[c].isnull().sum()}")

print("\nCategorical Cardinality:")
for c in ['State', 'District', 'Season', 'Crop', 'Crop_Group', 'Is_Vegetable_Group']:
    print(f"  {c:<20}: {df_yield[c].nunique()} unique categories")

print("\nTarget (Crop_Yield_MT_per_Hectare) Stats:")
print(df_yield['Crop_Yield_MT_per_Hectare'].describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95, 0.99]))

print("\n" + "="*80)
print("INSPECTING PIPELINE 2: MANDI PRICES SELECTED CROPS DATASET")
print("="*80)
df_mandi = pd.read_parquet('datasets/processed/mandi_prices_selected_crops.parquet')
print(f"Shape: {df_mandi.shape}")
print("\nColumns & Types:")
for c in df_mandi.columns:
    print(f"  {c:<26}: dtype={str(df_mandi[c].dtype):<12}, nunique={df_mandi[c].nunique():<6}, nulls={df_mandi[c].isnull().sum()}")

print("\nCategorical Cardinality:")
for c in ['State', 'District', 'Market', 'Commodity', 'Variety', 'Grade']:
    print(f"  {c:<20}: {df_mandi[c].nunique()} unique categories")

print("\nTemporal Coverage & Gaps:")
df_mandi['Arrival_Date'] = pd.to_datetime(df_mandi['Arrival_Date'])
print(f"Earliest Arrival_Date: {df_mandi['Arrival_Date'].min()}")
print(f"Latest Arrival_Date  : {df_mandi['Arrival_Date'].max()}")
for y, sub_y in df_mandi.groupby('Year'):
    print(f"  Year {y}: {len(sub_y):>9,d} rows | Dates: {sub_y['Arrival_Date'].min().strftime('%Y-%m-%d')} to {sub_y['Arrival_Date'].max().strftime('%Y-%m-%d')} | Markets: {sub_y['Market'].nunique()} | Commodities: {sub_y['Commodity'].nunique()}")

print("\nTarget (Modal_Price in Rs/Quintal) Stats:")
print(df_mandi['Modal_Price'].describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]))

print("\nLeakage Check: Correlation between Modal_Price and Min/Max Price:")
valid_prices = df_mandi[['Modal_Price', 'Min_Price', 'Max_Price']].dropna()
print(valid_prices.corr())
