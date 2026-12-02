import pandas as pd
import numpy as np

print("="*80)
print("1. CHECKING ARRIVAL DATE COVERAGE")
print("="*80)

# Check all-years and selected crops
df_mandi_all = pd.read_parquet('datasets/processed/mandi_prices_all_years.parquet', columns=['Arrival_Date', 'Year'])
print("All-Years Max Date overall:", df_mandi_all['Arrival_Date'].max())
sub_2026_all = df_mandi_all[df_mandi_all['Year'] == 2026]
print("All-Years 2026 Max Date:", sub_2026_all['Arrival_Date'].max())
print("All-Years 2026 Min Date:", sub_2026_all['Arrival_Date'].min())
print("All-Years 2026 dates value counts top 5 latest:")
print(sub_2026_all['Arrival_Date'].value_counts().sort_index(ascending=False).head(5))

df_mandi_sel = pd.read_parquet('datasets/processed/mandi_prices_selected_crops.parquet', columns=['Arrival_Date', 'Year'])
print("\nSelected Crops Max Date overall:", df_mandi_sel['Arrival_Date'].max())
sub_2026_sel = df_mandi_sel[df_mandi_sel['Year'] == 2026]
print("Selected Crops 2026 Max Date:", sub_2026_sel['Arrival_Date'].max())
print("Selected Crops 2026 Min Date:", sub_2026_sel['Arrival_Date'].min())
print("Selected Crops 2026 dates value counts top 5 latest:")
print(sub_2026_sel['Arrival_Date'].value_counts().sort_index(ascending=False).head(5))

print("\n" + "="*80)
print("2. CROP YIELD RECONCILIATION & ZERO PRODUCTION")
print("="*80)

df_raw_yield = pd.read_csv('datasets/raw/District-wise, season-wise crop production statistics from 1997.csv')
df_raw_yield.columns = df_raw_yield.columns.str.strip()
df_raw_yield['Crop'] = df_raw_yield['Crop'].str.strip()

target_crops = ['Rice', 'Wheat', 'Maize', 'Cotton(lint)', 'Soyabean', 'Arhar/Tur', 'Potato', 'Onion', 'Tomato']
raw_targets = df_raw_yield[df_raw_yield['Crop'].isin(target_crops)].copy()

print(f"Raw Target Crops Total Rows: {len(raw_targets):,}")
print("Raw Target Rows in 2015:", (raw_targets['Crop_Year'] == 2015).sum())
print("Raw Target Rows in 2015 with missing Production:", ((raw_targets['Crop_Year'] == 2015) & (raw_targets['Production'].isnull())).sum())
print("Raw Target Rows in 2015 with zero Production:", ((raw_targets['Crop_Year'] == 2015) & (raw_targets['Production'] == 0)).sum())

targets_pre_2015 = raw_targets[raw_targets['Crop_Year'] < 2015]
print(f"Raw Target Rows (1997-2014): {len(targets_pre_2015):,}")
print("Missing Production in 1997-2014:", targets_pre_2015['Production'].isnull().sum())
print("Zero Production in 1997-2014:", (targets_pre_2015['Production'] == 0).sum())

df_clean_yield = pd.read_parquet('datasets/processed/crop_yield_cleaned.parquet')
print(f"Cleaned Yield Dataset Rows: {len(df_clean_yield):,}")
print("Cleaned Dataset Zero Production Count:", df_clean_yield['Is_Zero_Production'].sum())
print("Cleaned Dataset Zero Production by Crop:")
print(df_clean_yield[df_clean_yield['Is_Zero_Production']]['Crop'].value_counts())

print("\nReconciliation arithmetic:")
print(f"  Raw Target Crop Rows               : {len(raw_targets)}")
print(f"  Minus 2015 Records                  : -{(raw_targets['Crop_Year'] == 2015).sum()}")
print(f"  Minus Missing Production (1997-2014): -{targets_pre_2015['Production'].isnull().sum()}")
print(f"  Expected Cleaned Rows               : {len(raw_targets) - (raw_targets['Crop_Year'] == 2015).sum() - targets_pre_2015['Production'].isnull().sum()}")
print(f"  Actual Cleaned Rows                 : {len(df_clean_yield)}")
print(f"  Match: {len(df_clean_yield) == (len(raw_targets) - (raw_targets['Crop_Year'] == 2015).sum() - targets_pre_2015['Production'].isnull().sum())}")
