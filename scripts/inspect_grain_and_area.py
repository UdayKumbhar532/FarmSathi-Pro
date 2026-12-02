import pandas as pd
import numpy as np

print("="*80)
print("1. AREA_HECTARES INVESTIGATION")
print("="*80)
df_yield = pd.read_parquet('datasets/processed/crop_yield_cleaned.parquet')
print("Area_Hectares description:")
print(df_yield['Area_Hectares'].describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]))
print(f"Number of records with Area > 100 ha: {(df_yield['Area_Hectares'] > 100).sum()} ({(df_yield['Area_Hectares'] > 100).sum()/len(df_yield)*100:.1f}%)")
print(f"Number of records with Area > 1,000 ha: {(df_yield['Area_Hectares'] > 1000).sum()} ({(df_yield['Area_Hectares'] > 1000).sum()/len(df_yield)*100:.1f}%)")
print(f"Number of records with Area > 10,000 ha: {(df_yield['Area_Hectares'] > 10000).sum()} ({(df_yield['Area_Hectares'] > 10000).sum()/len(df_yield)*100:.1f}%)")

print("\n" + "="*80)
print("2. PRICE DATA GRAIN INVESTIGATION")
print("="*80)
df_mandi = pd.read_parquet('datasets/processed/mandi_prices_selected_crops.parquet')
print(f"Total rows in selected crops: {len(df_mandi):,}")

# Group by (Market, Commodity, Arrival_Date)
grp_mc_date = df_mandi.groupby(['Market', 'Commodity', 'Arrival_Date']).size()
print(f"Unique (Market, Commodity, Arrival_Date) combinations: {len(grp_mc_date):,}")
print(f"Combinations with > 1 row: {(grp_mc_date > 1).sum():,} ({(grp_mc_date > 1).sum()/len(grp_mc_date)*100:.2f}%)")
print(f"Max rows for a single (Market, Commodity, Arrival_Date): {grp_mc_date.max()}")

# Inspect what varies when there are multiple rows for the same (Market, Commodity, Arrival_Date)
multi_keys = grp_mc_date[grp_mc_date > 1].index[:5]
print("\nSample instances with multiple records on the same Market, Commodity, Arrival_Date:")
for m, c, d in multi_keys:
    sample = df_mandi[(df_mandi['Market'] == m) & (df_mandi['Commodity'] == c) & (df_mandi['Arrival_Date'] == d)]
    print(f"\n--- Market: {m} | Commodity: {c} | Date: {d} ({len(sample)} rows) ---")
    print(sample[['Variety', 'Grade', 'Min_Price', 'Max_Price', 'Modal_Price']])

# Group by (Market, Commodity, Variety, Grade, Arrival_Date)
grp_full_key = df_mandi.groupby(['Market', 'Commodity', 'Variety', 'Grade', 'Arrival_Date']).size()
print(f"\nUnique (Market, Commodity, Variety, Grade, Arrival_Date) combinations: {len(grp_full_key):,}")
print(f"Combinations with > 1 row on full key: {(grp_full_key > 1).sum():,} ({(grp_full_key > 1).sum()/len(grp_full_key)*100:.4f}%)")
if (grp_full_key > 1).sum() > 0:
    print("Sample duplicate full keys:")
    dup_keys = grp_full_key[grp_full_key > 1].index[:3]
    for m, c, v, g, d in dup_keys:
        sample_dup = df_mandi[(df_mandi['Market'] == m) & (df_mandi['Commodity'] == c) & (df_mandi['Variety'] == v) & (df_mandi['Grade'] == g) & (df_mandi['Arrival_Date'] == d)]
        print(f"\n--- Market: {m} | Comm: {c} | Var: {v} | Grade: {g} | Date: {d} ---")
        print(sample_dup[['State', 'District', 'Min_Price', 'Max_Price', 'Modal_Price']])
