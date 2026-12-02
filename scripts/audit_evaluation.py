import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

# Paths
FEATURES_DIR = os.path.join('ml_training', 'features')
SAVED_MODELS_DIR = os.path.join('ml_training', 'saved_models')
TEST_PRICE_PATH = os.path.join(FEATURES_DIR, 'crop_price_test.parquet')
TRAIN_PRICE_PATH = os.path.join(FEATURES_DIR, 'crop_price_train.parquet')
VAL_PRICE_PATH = os.path.join(FEATURES_DIR, 'crop_price_val.parquet')

def calculate_metrics(y_true, y_pred):
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    denom = float(np.sum(np.abs(y_true)))
    wape = float(np.sum(np.abs(y_true - y_pred)) / denom * 100) if denom > 0 else None
    return {'mae': mae, 'rmse': rmse, 'r2': r2, 'wape': wape}

def audit():
    print("="*80)
    print("PHASE 3 STEP 3 AUDIT INVESTIGATION")
    print("="*80)

    # 1. Load Price Test Data
    df_test = pd.read_parquet(TEST_PRICE_PATH)
    print(f"Loaded crop_price_test.parquet: {len(df_test):,} rows, {df_test.shape[1]} columns")

    feature_cols = [
        'State_Code', 'District_Code', 'Market_Code', 'Commodity_Code',
        'Variety_Code', 'Grade_Code', 'Season_Code',
        'Year', 'Month', 'Day', 'DayOfWeek', 'DayOfYear',
        'Month_Sin', 'Month_Cos', 'DayOfYear_Sin', 'DayOfYear_Cos',
        'Lag_1_Price', 'Days_Since_Last_Arrival',
        'Rolling_7D_Price', 'Rolling_14D_Price', 'Rolling_30D_Price', 'Price_Ratio_30D',
        'Has_Lag_1', 'Has_Rolling_14D'
    ]

    imputer = joblib.load(os.path.join(SAVED_MODELS_DIR, 'price_feature_imputer.joblib'))
    X_test_raw = df_test[feature_cols].copy()
    X_test_imp = pd.DataFrame(imputer.transform(X_test_raw), columns=feature_cols)
    y_test = df_test['Modal_Price'].values

    # Common subset: where Lag_1_Price is not null (baseline has valid prediction)
    mask_common = df_test['Lag_1_Price'].notnull()
    print(f"\nCommon subset mask sum (valid Lag-1): {mask_common.sum():,} rows out of {len(df_test):,}")

    y_test_common = y_test[mask_common]
    baseline_pred_common = df_test.loc[mask_common, 'Lag_1_Price'].values

    baseline_metrics_common = calculate_metrics(y_test_common, baseline_pred_common)
    print(f"Baseline A on Common Subset ({len(y_test_common):,} rows):")
    print(f"  MAE: {baseline_metrics_common['mae']:.2f} | RMSE: {baseline_metrics_common['rmse']:.2f} | R2: {baseline_metrics_common['r2']:.4f} | WAPE: {baseline_metrics_common['wape']:.2f}%")

    # Load ML models
    model_names = [
        ('Ridge Regression', 'price_ridge_regression.joblib', True),
        ('Decision Tree', 'price_decision_tree_regressor.joblib', True),
        ('Random Forest', 'price_random_forest_regressor.joblib', True),
        ('XGBoost', 'price_xgboost_regressor.joblib', False),
        ('LightGBM', 'price_lightgbm_regressor.joblib', False),
        ('CatBoost', 'price_catboost_regressor.joblib', True),
    ]

    price_common_results = {'Baseline (Lag-1 Persistence)': baseline_metrics_common}
    price_full_results = {}

    for name, filename, needs_imp in model_names:
        model_path = os.path.join(SAVED_MODELS_DIR, filename)
        model = joblib.load(model_path)

        X_input = X_test_imp if needs_imp else X_test_raw
        y_pred = model.predict(X_input)
        y_pred = np.clip(y_pred, 0.0, None)

        # Full test set (102,968)
        full_metrics = calculate_metrics(y_test, y_pred)
        price_full_results[name] = full_metrics

        # Common subset (92,028)
        common_metrics = calculate_metrics(y_test_common, y_pred[mask_common])
        price_common_results[name] = common_metrics

        print(f"\nModel: {name}")
        print(f"  [Common Subset - 92,028 recs] MAE: {common_metrics['mae']:.2f} | RMSE: {common_metrics['rmse']:.2f} | R2: {common_metrics['r2']:.4f} | WAPE: {common_metrics['wape']:.2f}%")
        print(f"  [Full Test - 102,968 recs]   MAE: {full_metrics['mae']:.2f} | RMSE: {full_metrics['rmse']:.2f} | R2: {full_metrics['r2']:.4f} | WAPE: {full_metrics['wape']:.2f}%")

    # 2. Unseen Market Investigation
    print("\n" + "="*80)
    print("UNSEEN MARKET AUDIT")
    print("="*80)
    known_mask = df_test['Market_Code'] != -1
    unseen_mask = ~known_mask

    known_count = int(known_mask.sum())
    unseen_count = int(unseen_mask.sum())
    known_markets = df_test.loc[known_mask, 'Market'].nunique()
    unseen_markets = df_test.loc[unseen_mask, 'Market'].nunique()
    total_test_markets = df_test['Market'].nunique()

    print(f"Total Test Records: {len(df_test):,}")
    print(f"Total Distinct Markets in Test: {total_test_markets:,}")
    print(f"Known Market Records: {known_count:,} ({known_count/len(df_test)*100:.2f}%) across {known_markets} distinct markets")
    print(f"Unseen Market Records: {unseen_count:,} ({unseen_count/len(df_test)*100:.2f}%) across {unseen_markets} distinct markets")

    # Why are so many unseen? Check training markets
    df_train = pd.read_parquet(TRAIN_PRICE_PATH, columns=['Market'])
    train_markets = set(df_train['Market'].unique())
    print(f"Total Distinct Markets in Training Set: {len(train_markets):,}")

    test_markets_set = set(df_test['Market'].unique())
    overlap_markets = test_markets_set.intersection(train_markets)
    print(f"Intersection of Test Markets with Training Markets: {len(overlap_markets)} markets")
    print(f"Test markets NOT in Training Set: {len(test_markets_set - train_markets)} markets")

    # Sample unseen market names vs training market names
    print("Sample unseen test market names:", list(test_markets_set - train_markets)[:10])
    print("Sample known test market names:", list(overlap_markets)[:10])

    # Unseen vs Known performance for all models
    unseen_audit_results = {}
    known_audit_results = {}
    for name, filename, needs_imp in model_names:
        model_path = os.path.join(SAVED_MODELS_DIR, filename)
        model = joblib.load(model_path)
        X_input = X_test_imp if needs_imp else X_test_raw
        y_pred = model.predict(X_input)
        y_pred = np.clip(y_pred, 0.0, None)

        m_known = calculate_metrics(y_test[known_mask], y_pred[known_mask])
        m_unseen = calculate_metrics(y_test[unseen_mask], y_pred[unseen_mask])
        known_audit_results[name] = m_known
        unseen_audit_results[name] = m_unseen

    # 3. Crop Yield Audit
    print("\n" + "="*80)
    print("CROP YIELD AUDIT")
    print("="*80)
    TEST_YIELD_PATH = os.path.join(FEATURES_DIR, 'crop_yield_test.parquet')
    df_yield_test = pd.read_parquet(TEST_YIELD_PATH)
    print(f"Loaded crop_yield_test.parquet: {len(df_yield_test):,} rows")

    # Verify zero-yield exclusion
    zero_yield_in_test = (df_yield_test['Crop_Yield_MT_per_Hectare'] == 0.0).sum()
    print(f"Zero yield records in test set: {zero_yield_in_test} (Must be 0)")

    # Check zero cases file
    ZERO_CASES_PATH = os.path.join(FEATURES_DIR, 'crop_yield_zero_cases.parquet')
    df_zeros = pd.read_parquet(ZERO_CASES_PATH)
    print(f"Isolated zero cases in {ZERO_CASES_PATH}: {len(df_zeros):,} rows")

    # Re-evaluate all yield models on 3,114 test records
    yield_tree_features = [
        'State_Code', 'District_Code', 'Season_Code', 'Crop_Code',
        'Crop_Group_Code', 'Is_Vegetable_Group', 'Crop_Year',
        'Trend_Index', 'Area_Hectares_Log'
    ]
    X_yield_tree = df_yield_test[yield_tree_features].copy()
    y_yield_test = df_yield_test['Crop_Yield_MT_per_Hectare'].values

    # Baseline metrics from baseline json
    with open(os.path.join('ml_training', 'results', 'crop_yield_baseline_metrics.json')) as f:
        yield_base_meta = json.load(f)

    yield_models = [
        ('Hierarchical Baseline', None, 'baseline'),
        ('Ridge Regression', 'yield_ridge_regression.joblib', 'ridge'),
        ('Decision Tree', 'yield_decision_tree_regressor.joblib', 'tree'),
        ('Random Forest', 'yield_random_forest_regressor.joblib', 'tree'),
        ('XGBoost', 'yield_xgboost_regressor.joblib', 'tree'),
        ('LightGBM', 'yield_lightgbm_regressor.joblib', 'tree'),
        ('CatBoost', 'yield_catboost_regressor.joblib', 'tree')
    ]

    yield_results = {}
    for name, filename, mtype in yield_models:
        if mtype == 'baseline':
            yield_results[name] = {
                'mae': yield_base_meta['test_metrics']['mae'],
                'rmse': yield_base_meta['test_metrics']['rmse'],
                'r2': yield_base_meta['test_metrics']['r2']
            }
        elif mtype == 'ridge':
            model = joblib.load(os.path.join(SAVED_MODELS_DIR, filename))
            y_pred = model.predict(df_yield_test)
            y_pred = np.clip(y_pred, 0.0, None)
            yield_results[name] = calculate_metrics(y_yield_test, y_pred)
        else:
            model = joblib.load(os.path.join(SAVED_MODELS_DIR, filename))
            y_pred = model.predict(X_yield_tree)
            y_pred = np.clip(y_pred, 0.0, None)
            yield_results[name] = calculate_metrics(y_yield_test, y_pred)

        print(f"Yield Model: {name:<25} | Test MAE: {yield_results[name]['mae']:.4f} MT/ha | RMSE: {yield_results[name]['rmse']:.4f} | R2: {yield_results[name]['r2']:.4f}")

    return {
        'price_common_subset_92028': price_common_results,
        'price_full_test_102968': price_full_results,
        'unseen_markets_audit': {
            'known_records': known_count,
            'known_markets': known_markets,
            'known_results': known_audit_results,
            'unseen_records': unseen_count,
            'unseen_markets': unseen_markets,
            'unseen_results': unseen_audit_results,
            'total_test_markets': total_test_markets,
            'train_markets': len(train_markets),
            'overlap_markets': len(overlap_markets)
        },
        'crop_yield_audit': yield_results
    }

if __name__ == '__main__':
    audit_data = audit()
    with open('ml_training/results/temp_audit_raw.json', 'w') as f:
        json.dump(audit_data, f, indent=2)
    print("\nSaved temp_audit_raw.json successfully.")
