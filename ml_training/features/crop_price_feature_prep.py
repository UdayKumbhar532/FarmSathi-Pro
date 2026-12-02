import os
import json
import time
import numpy as np
import pandas as pd

DATASET_PATH = os.path.join('datasets', 'processed', 'mandi_prices_selected_crops.parquet')
FEATURES_DIR = os.path.join('ml_training', 'features')
os.makedirs(FEATURES_DIR, exist_ok=True)

PIPELINE_META_PATH = os.path.join(FEATURES_DIR, 'crop_price_feature_pipeline.json')

def run_crop_price_feature_engineering():
    print("=" * 80)
    print("FARMSATHI PRO: PIPELINE 2 — CROP PRICE LEAKAGE-FREE FEATURE ENGINEERING")
    print("=" * 80)

    t0 = time.time()
    print(f"Loading mandi prices dataset: {DATASET_PATH}...")
    columns = [
        'State', 'District', 'Market', 'Commodity', 'Variety', 'Grade',
        'Commodity_Code', 'Year', 'Arrival_Date', 'Modal_Price', 'Min_Price', 'Max_Price'
    ]
    df = pd.read_parquet(DATASET_PATH, columns=columns)
    df['Arrival_Date'] = pd.to_datetime(df['Arrival_Date'])
    print(f"Loaded {len(df):,} records in {time.time()-t0:.2f}s.")

    # 1. STRICT EXCLUSION OF CONTEMPORANEOUS LEAKAGE FEATURES
    print("\nStrictly excluding contemporaneous Min_Price and Max_Price from input features...")
    df = df.drop(columns=['Min_Price', 'Max_Price'])

    # 2. CALENDAR & CYCLICAL FEATURE ENGINEERING
    print("Engineering calendar and cyclical date features...")
    df['Month'] = df['Arrival_Date'].dt.month
    df['Day'] = df['Arrival_Date'].dt.day
    df['DayOfWeek'] = df['Arrival_Date'].dt.dayofweek
    df['DayOfYear'] = df['Arrival_Date'].dt.dayofyear

    # Agricultural Season Definition:
    # Kharif: July to October (Months 7-10)
    # Rabi: November to April (Months 11, 12, 1, 2, 3, 4)
    # Zaid/Summer: May to June (Months 5-6)
    def assign_season(month):
        if 7 <= month <= 10:
            return 'Kharif'
        elif month in [11, 12, 1, 2, 3, 4]:
            return 'Rabi'
        else:
            return 'Zaid'

    df['Season'] = df['Month'].map(assign_season)

    # Cyclical Trigonometric Encodings
    df['Month_Sin'] = np.sin(2 * np.pi * df['Month'] / 12.0)
    df['Month_Cos'] = np.cos(2 * np.pi * df['Month'] / 12.0)
    df['DayOfYear_Sin'] = np.sin(2 * np.pi * df['DayOfYear'] / 365.25)
    df['DayOfYear_Cos'] = np.cos(2 * np.pi * df['DayOfYear'] / 365.25)

    # 3. HISTORICAL LAG & ROLLING FEATURES (STRICTLY PREVIOUS QUOTES)
    group_cols = ['State', 'District', 'Market', 'Commodity', 'Variety', 'Grade', 'Year']
    print(f"\nSorting records by grouping keys {group_cols} and Arrival_Date...")
    t1 = time.time()
    df = df.sort_values(group_cols + ['Arrival_Date']).reset_index(drop=True)
    print(f"Sorted in {time.time()-t1:.2f}s.")

    # Lag 1 Price and Days Since Last Arrival
    print("Computing Lag-1 previous price and calendar gap...")
    t2 = time.time()
    df['Lag_1_Price'] = df.groupby(group_cols)['Modal_Price'].shift(1)
    df['Lag_1_Date'] = df.groupby(group_cols)['Arrival_Date'].shift(1)
    df['Days_Since_Last_Arrival'] = (df['Arrival_Date'] - df['Lag_1_Date']).dt.days
    df = df.drop(columns=['Lag_1_Date'])
    print(f"Lag-1 computed in {time.time()-t2:.2f}s.")

    # Rolling Windows strictly prior to date t (closed='left')
    print("Computing 7D, 14D, and 30D previous-only rolling averages (closed='left')...")
    t3 = time.time()
    rolling_obj = (
        df.set_index('Arrival_Date')
        .groupby(group_cols)['Modal_Price']
    )
    df['Rolling_7D_Price'] = rolling_obj.rolling('7D', closed='left').mean().values
    df['Rolling_14D_Price'] = rolling_obj.rolling('14D', closed='left').mean().values
    df['Rolling_30D_Price'] = rolling_obj.rolling('30D', closed='left').mean().values
    print(f"Rolling statistics computed in {time.time()-t3:.2f}s.")

    # Relative Price Momentum (Lag_1 / Rolling_30D)
    df['Price_Ratio_30D'] = np.where(
        (df['Rolling_30D_Price'].notnull()) & (df['Rolling_30D_Price'] > 0),
        df['Lag_1_Price'] / df['Rolling_30D_Price'],
        np.nan
    )

    # Coverage & Missing History Tracking Indicators
    df['Has_Lag_1'] = df['Lag_1_Price'].notnull()
    df['Has_Rolling_14D'] = df['Rolling_14D_Price'].notnull()

    # 4. CHRONOLOGICAL SPLIT ENFORCEMENT
    val_start = pd.to_datetime('2025-09-01')
    val_end = pd.to_datetime('2025-12-31')
    test_start = pd.to_datetime('2026-01-01')
    test_end = pd.to_datetime('2026-04-20')

    train_mask = df['Arrival_Date'] < val_start
    val_mask = (df['Arrival_Date'] >= val_start) & (df['Arrival_Date'] <= val_end)
    test_mask = (df['Arrival_Date'] >= test_start) & (df['Arrival_Date'] <= test_end)

    df_train = df[train_mask].copy()
    df_val = df[val_mask].copy()
    df_test = df[test_mask].copy()

    print(f"\nChronological Split Verification:")
    print(f"  Training Set   (<= 2025-08-31)          : {len(df_train):,} rows ({len(df_train)/len(df)*100:.2f}%)")
    print(f"  Validation Set (2025-09-01 to 2025-12-31): {len(df_val):,} rows ({len(df_val)/len(df)*100:.2f}%)")
    print(f"  Holdout Test   (2026-01-01 to 2026-04-20): {len(df_test):,} rows ({len(df_test)/len(df)*100:.2f}%)")

    # 5. CATEGORICAL ENCODING FITTED ON TRAINING SET ONLY
    cat_cols_to_encode = ['State', 'District', 'Market', 'Commodity', 'Variety', 'Grade', 'Season']
    print(f"\nFitting categorical encoders strictly on Training Data for: {cat_cols_to_encode}")
    
    cat_mappings = {}
    for col in cat_cols_to_encode:
        unique_cats = sorted(df_train[col].dropna().unique().tolist())
        cat_to_int = {cat: idx for idx, cat in enumerate(unique_cats)}
        cat_mappings[col] = {
            'categories_count': len(unique_cats),
            'unknown_code': -1
        }
        
        col_encoded = f"{col}_Code"
        df_train[col_encoded] = df_train[col].map(cat_to_int).fillna(-1).astype(int)
        df_val[col_encoded] = df_val[col].map(cat_to_int).fillna(-1).astype(int)
        df_test[col_encoded] = df_test[col].map(cat_to_int).fillna(-1).astype(int)

    # Audit Unseen Categories
    print("\nCategorical Unseen Category Audits:")
    for col in cat_cols_to_encode:
        col_encoded = f"{col}_Code"
        unseen_val = int((df_val[col_encoded] == -1).sum())
        unseen_test = int((df_test[col_encoded] == -1).sum())
        print(f"  {col:<12}: Training unique={cat_mappings[col]['categories_count']:>5} | "
              f"Val Unseen={unseen_val:>5} ({unseen_val/len(df_val)*100:>5.2f}%) | "
              f"Test Unseen={unseen_test:>5} ({unseen_test/len(df_test)*100:>5.2f}%)")

    # Feature List
    feature_cols = [
        # Original Categorical strings (for native LightGBM / CatBoost)
        'State', 'District', 'Market', 'Commodity', 'Variety', 'Grade', 'Season',
        # Integer Encodings (with -1 for unseen, for XGBoost / Random Forest)
        'State_Code', 'District_Code', 'Market_Code', 'Commodity_Code', 'Variety_Code', 'Grade_Code', 'Season_Code',
        # Calendar Features
        'Year', 'Month', 'Day', 'DayOfWeek', 'DayOfYear',
        # Cyclical Features
        'Month_Sin', 'Month_Cos', 'DayOfYear_Sin', 'DayOfYear_Cos',
        # Previous Historical Price Features (strictly prior quotes)
        'Lag_1_Price', 'Days_Since_Last_Arrival',
        'Rolling_7D_Price', 'Rolling_14D_Price', 'Rolling_30D_Price', 'Price_Ratio_30D',
        # Coverage Indicators
        'Has_Lag_1', 'Has_Rolling_14D',
        # Target
        'Modal_Price'
    ]

    df_train = df_train[feature_cols].copy()
    df_val = df_val[feature_cols].copy()
    df_test = df_test[feature_cols].copy()

    # Save Engineered Datasets
    train_path = os.path.join(FEATURES_DIR, 'crop_price_train.parquet')
    val_path = os.path.join(FEATURES_DIR, 'crop_price_val.parquet')
    test_path = os.path.join(FEATURES_DIR, 'crop_price_test.parquet')

    print(f"\nWriting engineered price datasets to {FEATURES_DIR}...")
    t4 = time.time()
    df_train.to_parquet(train_path, index=False)
    df_val.to_parquet(val_path, index=False)
    df_test.to_parquet(test_path, index=False)
    print(f"Parquet files written in {time.time()-t4:.2f}s.")

    # Save Metadata
    pipeline_meta = {
        'pipeline': 'Crop Price Leakage-Free Feature Engineering',
        'target_column': 'Modal_Price',
        'feature_columns': [c for c in feature_cols if c != 'Modal_Price'],
        'excluded_leakage_columns': ['Min_Price', 'Max_Price'],
        'grouping_keys_for_lags': group_cols,
        'splits': {
            'train_range': '<= 2025-08-31',
            'train_count': len(df_train),
            'val_range': '2025-09-01 to 2025-12-31',
            'val_count': len(df_val),
            'test_range': '2026-01-01 to 2026-04-20',
            'test_count': len(df_test)
        },
        'categorical_encoders': cat_mappings,
        'coverage_statistics': {
            'validation': {
                'has_lag_1_count': int(df_val['Has_Lag_1'].sum()),
                'has_lag_1_pct': float(df_val['Has_Lag_1'].mean() * 100),
                'has_rolling_14d_count': int(df_val['Has_Rolling_14D'].sum()),
                'has_rolling_14d_pct': float(df_val['Has_Rolling_14D'].mean() * 100)
            },
            'testing': {
                'has_lag_1_count': int(df_test['Has_Lag_1'].sum()),
                'has_lag_1_pct': float(df_test['Has_Lag_1'].mean() * 100),
                'has_rolling_14d_count': int(df_test['Has_Rolling_14D'].sum()),
                'has_rolling_14d_pct': float(df_test['Has_Rolling_14D'].mean() * 100)
            }
        }
    }

    with open(PIPELINE_META_PATH, 'w', encoding='utf-8') as f:
        json.dump(pipeline_meta, f, indent=2)

    print(f"Pipeline metadata written to: {PIPELINE_META_PATH}")
    return pipeline_meta

if __name__ == '__main__':
    run_crop_price_feature_engineering()
