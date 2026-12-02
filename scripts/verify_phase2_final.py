import os
import pyarrow.parquet as pq
import pandas as pd
import numpy as np

print("="*80)
print("     FARMSATHI PRO: PHASE 2 COMPREHENSIVE FINAL VERIFICATION")
print("="*80)

results = []

def record_check(category, check_name, expected, actual, passed, details=""):
    results.append({
        'Category': category,
        'Check': check_name,
        'Expected': expected,
        'Actual': actual,
        'Result': 'PASS' if passed else 'FAIL',
        'Details': details
    })
    status_str = "PASS" if passed else "FAIL"
    print(f"[{status_str}] {category} -> {check_name}: {details}")

# -------------------------------------------------------------
# 1. FILE EXISTENCE & INTEGRITY
# -------------------------------------------------------------
expected_files = {
    'Raw Mandi 2015 Parquet': 'datasets/raw/mandi_daily_2015.parquet',
    'Raw Mandi 2020 Parquet': 'datasets/raw/mandi_daily_2020.parquet',
    'Raw Mandi 2025 Parquet': 'datasets/raw/mandi_daily_2025.parquet',
    'Raw Mandi 2026 Parquet': 'datasets/raw/mandi_daily_2026.parquet',
    'Raw Crop Yield CSV': 'datasets/raw/District-wise, season-wise crop production statistics from 1997.csv',
    'Processed Mandi All Years Parquet': 'datasets/processed/mandi_prices_all_years.parquet',
    'Processed Mandi Selected Crops Parquet': 'datasets/processed/mandi_prices_selected_crops.parquet',
    'Processed Crop Yield CSV': 'datasets/processed/crop_yield_cleaned.csv',
    'Processed Crop Yield Parquet': 'datasets/processed/crop_yield_cleaned.parquet',
    'Crop Yield Summary CSV': 'datasets/reports/crop_yield_preprocessing_summary.csv',
    'Crop Yield Excluded Records CSV': 'datasets/reports/crop_yield_excluded_records.csv',
    'Crop Yield Final Quality Report': 'datasets/reports/crop_yield_final_quality_report.txt',
    'Crop Yield Recommendations Report': 'datasets/reports/crop_yield_preprocessing_recommendations.txt',
    'Crop Yield Initial Quality Report': 'datasets/reports/crop_yield_quality_report.txt',
}

for name, path in expected_files.items():
    exists = os.path.exists(path)
    sz = os.path.getsize(path) if exists else 0
    passed = exists and (sz > 0)
    record_check('File Existence', name, "Exists on disk (> 0 bytes)", f"Exists={exists}, Size={sz:,} bytes", passed)

# -------------------------------------------------------------
# 2. RAW DATASET INVARIANCE
# -------------------------------------------------------------
# Fast metadata inspection of raw parquet files
raw_mandi_counts = {
    2015: pq.ParquetFile('datasets/raw/mandi_daily_2015.parquet').metadata.num_rows,
    2020: pq.ParquetFile('datasets/raw/mandi_daily_2020.parquet').metadata.num_rows,
    2025: pq.ParquetFile('datasets/raw/mandi_daily_2025.parquet').metadata.num_rows,
    2026: pq.ParquetFile('datasets/raw/mandi_daily_2026.parquet').metadata.num_rows,
}
total_raw_mandi = sum(raw_mandi_counts.values())
expected_raw_mandi = {2015: 3673823, 2020: 3548553, 2025: 5827604, 2026: 582310}
passed_raw_mandi = (raw_mandi_counts == expected_raw_mandi) and (total_raw_mandi == 13632290)
record_check('Raw Dataset Integrity', 'Raw Mandi Parquet Files Unchanged', '13,632,290 total rows', f'{total_raw_mandi:,} rows', passed_raw_mandi, details=str(raw_mandi_counts))

raw_csv_path = 'datasets/raw/District-wise, season-wise crop production statistics from 1997.csv'
df_raw_yield = pd.read_csv(raw_csv_path)
raw_yield_rows, raw_yield_cols = df_raw_yield.shape
passed_raw_yield = (raw_yield_rows == 246091) and (raw_yield_cols == 7)
record_check('Raw Dataset Integrity', 'Raw Crop Yield CSV Unchanged', '246,091 rows, 7 cols', f'{raw_yield_rows:,} rows, {raw_yield_cols} cols', passed_raw_yield)

# -------------------------------------------------------------
# 3. MANDI PIPELINE VERIFICATION
# -------------------------------------------------------------
mandi_all_meta = pq.ParquetFile('datasets/processed/mandi_prices_all_years.parquet').metadata
mandi_all_rows = mandi_all_meta.num_rows
mandi_all_cols = mandi_all_meta.num_columns
passed_mandi_all_shape = (mandi_all_rows == 13632290) and (mandi_all_cols == 12)
record_check('Mandi Pipeline', 'All-Years Row & Col Count', '13,632,290 rows, 12 cols', f'{mandi_all_rows:,} rows, {mandi_all_cols} cols', passed_mandi_all_shape)

# Read sample of all-years to check year distribution & schema
df_mandi_all_years_col = pd.read_parquet('datasets/processed/mandi_prices_all_years.parquet', columns=['Year'])
mandi_all_years_dict = df_mandi_all_years_col['Year'].value_counts().to_dict()
passed_mandi_all_years = (mandi_all_years_dict == expected_raw_mandi)
record_check('Mandi Pipeline', 'All-Years Year-Wise Match', str(expected_raw_mandi), str(mandi_all_years_dict), passed_mandi_all_years)

# Check selected crops
df_mandi_sel = pd.read_parquet('datasets/processed/mandi_prices_selected_crops.parquet')
sel_crops = sorted(df_mandi_sel['Commodity'].unique().tolist())
approved_mandi_crops = sorted([
    'Paddy (Dhan)(Common)',
    'Wheat',
    'Maize',
    'Cotton',
    'Soyabean',
    'Arhar (Tur/Red Gram)(Whole)',
    'Potato',
    'Onion',
    'Tomato'
])
passed_mandi_crops_list = (sel_crops == approved_mandi_crops)
record_check('Mandi Pipeline', 'Selected Crop Names', 'Exactly 9 approved commodities', f'{len(sel_crops)} crops: {sel_crops}', passed_mandi_crops_list)

mandi_sel_rows = len(df_mandi_sel)
passed_mandi_sel_count = (mandi_sel_rows == 3157735)
record_check('Mandi Pipeline', 'Selected Crops Row Count', '3,157,735 rows', f'{mandi_sel_rows:,} rows', passed_mandi_sel_count)

mandi_missing_modal = int(df_mandi_sel['Modal_Price'].isnull().sum())
passed_mandi_modal = (mandi_missing_modal == 0)
record_check('Mandi Pipeline', 'Modal_Price Missing Values', '0 nulls in Modal_Price', f'{mandi_missing_modal} nulls', passed_mandi_modal)

mandi_dups = int(df_mandi_sel.duplicated().sum())
passed_mandi_dups = (mandi_dups == 0)
record_check('Mandi Pipeline', 'Selected Crops Duplicate Rows', '0 duplicate rows', f'{mandi_dups} duplicates', passed_mandi_dups)

mandi_sel_years = sorted(df_mandi_sel['Year'].unique().tolist())
passed_mandi_year_cov = (mandi_sel_years == [2015, 2020, 2025, 2026])
record_check('Mandi Pipeline', 'Selected Crops Year Coverage', '[2015, 2020, 2025, 2026]', str(mandi_sel_years), passed_mandi_year_cov)

# -------------------------------------------------------------
# 4. CROP YIELD PIPELINE VERIFICATION
# -------------------------------------------------------------
df_yield_csv = pd.read_csv('datasets/processed/crop_yield_cleaned.csv')
df_yield_parquet = pd.read_parquet('datasets/processed/crop_yield_cleaned.parquet')

# CSV and Parquet row & col match
passed_yield_shapes = (df_yield_csv.shape == (65866, 14)) and (df_yield_parquet.shape == (65866, 14))
record_check('Crop Yield Pipeline', 'Cleaned Dataset Dimensions', '65,866 rows, 14 cols', f'CSV: {df_yield_csv.shape}, Parquet: {df_yield_parquet.shape}', passed_yield_shapes)

# Parquet vs CSV consistency
val_diff = np.max(np.abs(df_yield_csv['Crop_Yield_MT_per_Hectare'].values - df_yield_parquet['Crop_Yield_MT_per_Hectare'].values))
passed_val_diff = (val_diff < 1e-6) and (list(df_yield_csv.columns) == list(df_yield_parquet.columns))
record_check('Crop Yield Pipeline', 'CSV & Parquet Consistency', 'Exact match across all rows & cols', f'Max yield diff = {val_diff:.2e}', passed_val_diff)

# Crop names
yield_crops = sorted(list(set(df_yield_parquet['Crop'].unique())))
approved_yield_crops = sorted(['Rice', 'Wheat', 'Maize', 'Cotton(lint)', 'Soyabean', 'Arhar/Tur', 'Potato', 'Onion', 'Tomato'])
passed_yield_crops = (yield_crops == approved_yield_crops)
record_check('Crop Yield Pipeline', 'Approved Crop Names', 'Exactly 9 approved crops', f'{len(yield_crops)} crops: {yield_crops}', passed_yield_crops)

# Crop-wise counts check
crop_counts = df_yield_parquet['Crop'].value_counts().to_dict()
expected_crop_counts = {
    'Rice': 15003,
    'Maize': 13727,
    'Wheat': 7862,
    'Arhar/Tur': 7476,
    'Onion': 6984,
    'Potato': 6887,
    'Cotton(lint)': 4382,
    'Soyabean': 3177,
    'Tomato': 368
}
passed_crop_counts = (crop_counts == expected_crop_counts)
record_check('Crop Yield Pipeline', 'Crop-Wise Record Counts', str(expected_crop_counts), str(crop_counts), passed_crop_counts)

# Missing values check
yield_nulls = int(df_yield_parquet.isnull().sum().sum())
passed_yield_nulls = (yield_nulls == 0)
record_check('Crop Yield Pipeline', 'Missing Values Audit', '0 nulls in any column', f'{yield_nulls} total nulls', passed_yield_nulls)

# Duplicates check
yield_dups = int(df_yield_parquet.duplicated().sum())
passed_yield_dups = (yield_dups == 0)
record_check('Crop Yield Pipeline', 'Duplicate Rows Audit', '0 duplicates', f'{yield_dups} duplicates', passed_yield_dups)

# Year coverage (1997 to 2014, 2015 excluded)
min_y = int(df_yield_parquet['Crop_Year'].min())
max_y = int(df_yield_parquet['Crop_Year'].max())
has_2015 = int((df_yield_parquet['Crop_Year'] == 2015).sum()) > 0
unique_years = len(df_yield_parquet['Crop_Year'].unique())
passed_yield_years = (min_y == 1997) and (max_y == 2014) and (not has_2015) and (unique_years == 18)
record_check('Crop Yield Pipeline', 'Year Coverage (1997-2014, Exclude 2015)', '1997 to 2014 (18 continuous yrs), 2015 excluded', f'Min={min_y}, Max={max_y}, 2015 count={int((df_yield_parquet["Crop_Year"] == 2015).sum())}, Total yrs={unique_years}', passed_yield_years)

# Cotton unit conversion check
cotton_df = df_yield_parquet[df_yield_parquet['Crop'] == 'Cotton(lint)']
expected_cotton_mt = cotton_df['Production_Raw'] * 0.17
cotton_diff = float(np.max(np.abs(cotton_df['Production_MT'].values - expected_cotton_mt.values)))
passed_cotton_conv = (cotton_diff < 1e-6) and (cotton_df['Production_Unit'].unique().tolist() == ['Bales (170 kg)'])
record_check('Crop Yield Pipeline', 'Cotton Unit Conversion (170 kg Bales to MT)', 'Prod_MT == Prod_Raw * 0.17, Unit=Bales', f'Max diff={cotton_diff:.2e}, Unit={cotton_df["Production_Unit"].iloc[0]}', passed_cotton_conv)

# Non-cotton production unit check
non_cotton_df = df_yield_parquet[df_yield_parquet['Crop'] != 'Cotton(lint)']
non_cotton_diff = float(np.max(np.abs(non_cotton_df['Production_MT'].values - non_cotton_df['Production_Raw'].values)))
passed_non_cotton = (non_cotton_diff == 0.0) and (non_cotton_df['Production_Unit'].unique().tolist() == ['Metric Tonnes (MT)'])
record_check('Crop Yield Pipeline', 'Non-Cotton Units Standardized', 'Prod_MT == Prod_Raw, Unit=MT', f'Max diff={non_cotton_diff}, Unit={non_cotton_df["Production_Unit"].iloc[0]}', passed_non_cotton)

# Crop yield calculation check
expected_yield = df_yield_parquet['Production_MT'] / df_yield_parquet['Area_Hectares']
yield_calc_diff = float(np.max(np.abs(df_yield_parquet['Crop_Yield_MT_per_Hectare'].values - expected_yield.values)))
passed_yield_calc = (yield_calc_diff < 1e-6)
record_check('Crop Yield Pipeline', 'Yield Calculation (Prod_MT / Area)', 'Crop_Yield_MT_per_Hectare == Prod_MT / Area', f'Max diff={yield_calc_diff:.2e}', passed_yield_calc)

# Zero production handling
is_zero_prod = df_yield_parquet['Is_Zero_Production']
expected_is_zero = (df_yield_parquet['Production_Raw'] == 0.0)
passed_zero_flag = bool((is_zero_prod == expected_is_zero).all())
zero_count = int(is_zero_prod.sum())
passed_zero_handling = passed_zero_flag and (zero_count == 230)
record_check('Crop Yield Pipeline', 'Zero-Production Flagging & Retention', 'Flag matches Prod==0, Exactly 230 rows', f'Flag matches={passed_zero_flag}, Count={zero_count}', passed_zero_handling)

# Vegetable group check
veg_crops = {'Potato', 'Onion', 'Tomato'}
expected_veg_flag = df_yield_parquet['Crop'].isin(veg_crops)
actual_veg_flag = df_yield_parquet['Is_Vegetable_Group']
passed_veg_group = bool((expected_veg_flag == actual_veg_flag).all()) and (df_yield_parquet.loc[actual_veg_flag, 'Crop_Group'].unique().tolist() == ['Vegetables'])
record_check('Crop Yield Pipeline', 'Vegetable Group Engineered (Potato, Onion, Tomato)', 'Is_Veg=True for Potato/Onion/Tomato, Group=Vegetables', f'Flag matches={passed_veg_group}, Veg rows={actual_veg_flag.sum():,}', passed_veg_group)

# Negative & Infinite Yield Check
has_neg_yield = bool((df_yield_parquet['Crop_Yield_MT_per_Hectare'] < 0).any())
has_inf_yield = bool(np.isinf(df_yield_parquet['Crop_Yield_MT_per_Hectare']).any())
passed_no_neg_inf = (not has_neg_yield) and (not has_inf_yield)
record_check('Crop Yield Pipeline', 'No Negative or Infinite Yield Values', '0 negative, 0 infinite', f'Negative={has_neg_yield}, Infinite={has_inf_yield}', passed_no_neg_inf)

# High Yield Outliers Flagged
outliers_flagged = int(df_yield_parquet['Yield_Anomaly_Flag'].str.startswith('High Yield').sum())
passed_outliers = (outliers_flagged == 63)
record_check('Crop Yield Pipeline', 'High Yield Outliers Flagged for Review', 'Exactly 63 rows flagged for review', f'{outliers_flagged} rows flagged', passed_outliers)

print("\n" + "="*80)
total_checks = len(results)
passed_checks = sum(1 for r in results if r['Result'] == 'PASS')
failed_checks = total_checks - passed_checks
print(f"TOTAL CHECKS: {total_checks} | PASSED: {passed_checks} | FAILED: {failed_checks}")
print("="*80)

# Save results to a CSV report as well
df_res = pd.DataFrame(results)
df_res.to_csv('datasets/reports/phase2_final_verification_report.csv', index=False)
print("Verification report saved to datasets/reports/phase2_final_verification_report.csv")
