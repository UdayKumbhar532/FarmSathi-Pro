import os
import json
import numpy as np
import pandas as pd

# Directories
DATASET_PATH = os.path.join('datasets', 'processed', 'crop_yield_cleaned.parquet')
FEATURES_DIR = os.path.join('ml_training', 'features')
os.makedirs(FEATURES_DIR, exist_ok=True)

PIPELINE_META_PATH = os.path.join(FEATURES_DIR, 'crop_yield_feature_pipeline.json')

def run_crop_yield_feature_engineering():
    print("="*80)
    print("FARMSATHI PRO: PIPELINE 1 — CROP YIELD FEATURE ENGINEERING")
    print("="*80)

    print(f"Loading cleaned crop yield dataset: {DATASET_PATH}...")
    df = pd.read_parquet(DATASET_PATH)
    print(f"Total records: {len(df):,}, Columns: {df.shape[1]}")

    # Strict Exclusion of Fatal Leakage and Target-Derived Columns
    leakage_columns = [
        'Production_Raw',
        'Production_MT',
        'Production_Unit',
        'Is_Zero_Production',
        'Yield_Anomaly_Flag'
    ]
    print(f"\nStrictly excluding target-derived leakage columns: {leakage_columns}")
    df_clean = df.drop(columns=leakage_columns)

    # Positive-Yield Regression Scope Specification
    target_col = 'Crop_Yield_MT_per_Hectare'
    zero_yield_mask = df_clean[target_col] == 0.0
    df_zeros = df_clean[zero_yield_mask].copy()
    df_pos = df_clean[~zero_yield_mask].copy()

    # Save zero-production edge cases separately for validation audits
    zero_cases_path = os.path.join(FEATURES_DIR, 'crop_yield_zero_cases.parquet')
    df_zeros.to_parquet(zero_cases_path, index=False)
    print(f"Preserved {len(df_zeros):,} zero-yield edge cases in: {zero_cases_path}")
    print(f"Proceeding with {len(df_pos):,} positive-yield regression records.")

    # Temporal Split Boundaries (Strictly Preserved)
    train_mask = df_pos['Crop_Year'] <= 2011
    val_mask = df_pos['Crop_Year'].isin([2012, 2013])
    test_mask = df_pos['Crop_Year'] == 2014

    df_train = df_pos[train_mask].copy()
    df_val = df_pos[val_mask].copy()
    df_test = df_pos[test_mask].copy()

    print(f"\nTemporal Splits:")
    print(f"  Training Set   (1997-2011): {len(df_train):,} rows ({len(df_train)/len(df_pos)*100:.2f}%)")
    print(f"  Validation Set (2012-2013): {len(df_val):,} rows ({len(df_val)/len(df_pos)*100:.2f}%)")
    print(f"  Holdout Test   (2014)     : {len(df_test):,} rows ({len(df_test)/len(df_pos)*100:.2f}%)")

    # Feature Engineering
    # 1. Macro-scale regional acreage log-transformation: Area_Hectares_Log
    # (Captures non-linear diminishing returns of acreage concentration)
    print("\nEngineering numerical features...")
    for split_df in [df_train, df_val, df_test]:
        split_df['Area_Hectares_Log'] = np.log1p(split_df['Area_Hectares'])
        # Linear technological progress index (years since baseline 1997)
        split_df['Trend_Index'] = split_df['Crop_Year'] - 1997

    # 2. Categorical Encoders Fitted on Training Set ONLY
    cat_columns = ['State', 'District', 'Season', 'Crop', 'Crop_Group']
    print(f"Fitting categorical encoders on Training Data (1997-2011) ONLY for: {cat_columns}")
    
    cat_mappings = {}
    for col in cat_columns:
        # Get sorted unique categories from training set
        unique_cats = sorted(df_train[col].unique().tolist())
        # Mapping dict: category -> integer (0, 1, 2, ...)
        cat_to_int = {cat: idx for idx, cat in enumerate(unique_cats)}
        cat_mappings[col] = {
            'categories': unique_cats,
            'mapping': cat_to_int,
            'unknown_code': -1
        }
        
        # Apply encoding with safe fallback (-1) for unseen categories
        col_encoded = f"{col}_Code"
        df_train[col_encoded] = df_train[col].map(cat_to_int).fillna(-1).astype(int)
        df_val[col_encoded] = df_val[col].map(cat_to_int).fillna(-1).astype(int)
        df_test[col_encoded] = df_test[col].map(cat_to_int).fillna(-1).astype(int)

    # Check for unseen categories in val and test
    print("\nCategorical Unseen Audits:")
    for col in cat_columns:
        col_encoded = f"{col}_Code"
        unseen_val = int((df_val[col_encoded] == -1).sum())
        unseen_test = int((df_test[col_encoded] == -1).sum())
        print(f"  {col:<12}: Training unique={len(cat_mappings[col]['categories']):>3} | "
              f"Val Unseen={unseen_val:>3} ({unseen_val/len(df_val)*100:>5.2f}%) | "
              f"Test Unseen={unseen_test:>3} ({unseen_test/len(df_test)*100:>5.2f}%)")

    # Final Feature Column Ordering
    feature_cols = [
        # Original Categoricals (for LightGBM / CatBoost native categorical support)
        'State',
        'District',
        'Season',
        'Crop',
        'Crop_Group',
        # Categorical Integer Encodings (with -1 for unseen, for XGBoost / Random Forest)
        'State_Code',
        'District_Code',
        'Season_Code',
        'Crop_Code',
        'Crop_Group_Code',
        # Domain Grouping Flags
        'Is_Vegetable_Group',
        # Numerical & Macro-Concentration Features
        'Crop_Year',
        'Trend_Index',
        'Area_Hectares',
        'Area_Hectares_Log',
        # Target
        target_col
    ]

    df_train = df_train[feature_cols].copy()
    df_val = df_val[feature_cols].copy()
    df_test = df_test[feature_cols].copy()

    # Save Parquet Splits
    train_path = os.path.join(FEATURES_DIR, 'crop_yield_train.parquet')
    val_path = os.path.join(FEATURES_DIR, 'crop_yield_val.parquet')
    test_path = os.path.join(FEATURES_DIR, 'crop_yield_test.parquet')

    df_train.to_parquet(train_path, index=False)
    df_val.to_parquet(val_path, index=False)
    df_test.to_parquet(test_path, index=False)

    print(f"\nEngineered Datasets Saved:")
    print(f"  Train: {train_path} ({df_train.shape})")
    print(f"  Val  : {val_path} ({df_val.shape})")
    print(f"  Test : {test_path} ({df_test.shape})")

    # Serialize Pipeline Metadata
    pipeline_meta = {
        'pipeline': 'Crop Yield Feature Engineering',
        'target_column': target_col,
        'feature_columns': [c for c in feature_cols if c != target_col],
        'excluded_leakage_columns': leakage_columns,
        'splits': {
            'train_years': '1997-2011',
            'train_count': len(df_train),
            'val_years': '2012-2013',
            'val_count': len(df_val),
            'test_years': '2014',
            'test_count': len(df_test)
        },
        'categorical_mappings': {k: {'num_categories': len(v['categories']), 'unknown_code': v['unknown_code']} for k, v in cat_mappings.items()}
    }

    with open(PIPELINE_META_PATH, 'w', encoding='utf-8') as f:
        json.dump(pipeline_meta, f, indent=2)

    print(f"Feature pipeline metadata saved to: {PIPELINE_META_PATH}")
    return pipeline_meta

if __name__ == '__main__':
    run_crop_yield_feature_engineering()
