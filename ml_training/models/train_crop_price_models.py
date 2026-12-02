import os
import sys
import time
import json
import psutil
import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor

# Paths
FEATURES_DIR = os.path.join('ml_training', 'features')
SAVED_MODELS_DIR = os.path.join('ml_training', 'saved_models')
RESULTS_DIR = os.path.join('ml_training', 'results')
os.makedirs(SAVED_MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

TRAIN_PATH = os.path.join(FEATURES_DIR, 'crop_price_train.parquet')
VAL_PATH = os.path.join(FEATURES_DIR, 'crop_price_val.parquet')
TEST_PATH = os.path.join(FEATURES_DIR, 'crop_price_test.parquet')

TARGET_COL = 'Modal_Price'

def get_memory_usage_mb():
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 * 1024)

def calculate_metrics(y_true, y_pred):
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    denom = float(np.sum(np.abs(y_true)))
    wape = float(np.sum(np.abs(y_true - y_pred)) / denom * 100) if denom > 0 else None
    return {'mae': mae, 'rmse': rmse, 'r2': r2, 'wape': wape}

def run_crop_price_training():
    print("=" * 80)
    print("FARMSATHI PRO: PIPELINE 2 — ADVANCED CROP PRICE MODEL TRAINING")
    print("=" * 80)
    start_all = time.time()

    print(f"Loading datasets from {FEATURES_DIR}...")
    t_load = time.time()
    df_train = pd.read_parquet(TRAIN_PATH)
    df_val = pd.read_parquet(VAL_PATH)
    df_test = pd.read_parquet(TEST_PATH)
    print(f"Loaded datasets in {time.time()-t_load:.2f}s:")
    print(f"  Train samples (<= 2025-08-31)       : {len(df_train):,}")
    print(f"  Val samples   (2025-09-01 to 12-31) : {len(df_val):,}")
    print(f"  Test samples  (2026-01-01 to 04-20) : {len(df_test):,}")

    feature_cols = [
        'State_Code', 'District_Code', 'Market_Code', 'Commodity_Code',
        'Variety_Code', 'Grade_Code', 'Season_Code',
        'Year', 'Month', 'Day', 'DayOfWeek', 'DayOfYear',
        'Month_Sin', 'Month_Cos', 'DayOfYear_Sin', 'DayOfYear_Cos',
        'Lag_1_Price', 'Days_Since_Last_Arrival',
        'Rolling_7D_Price', 'Rolling_14D_Price', 'Rolling_30D_Price', 'Price_Ratio_30D',
        'Has_Lag_1', 'Has_Rolling_14D'
    ]

    print(f"\nFeature set ({len(feature_cols)} features): {feature_cols}")

    X_train = df_train[feature_cols].copy()
    y_train = df_train[TARGET_COL].values

    X_val = df_val[feature_cols].copy()
    y_val = df_val[TARGET_COL].values

    X_test = df_test[feature_cols].copy()
    y_test = df_test[TARGET_COL].values

    # Test set subsets: Known markets vs Unseen markets
    known_mask = df_test['Market_Code'] != -1
    unseen_mask = ~known_mask
    print(f"Test Set Subsets: Known Markets = {known_mask.sum():,} ({known_mask.mean()*100:.2f}%), Unseen Markets = {unseen_mask.sum():,} ({unseen_mask.mean()*100:.2f}%)")

    # Fit Imputer on Training Data ONLY for Scikit-learn models (Ridge, DecisionTree, RandomForest)
    print("\nFitting SimpleImputer(strategy='median') on Training Features for linear/tree models...")
    t_imp = time.time()
    imputer = SimpleImputer(strategy='median')
    imputer.fit(X_train)
    
    # Save the imputer for deployment inference
    joblib.dump(imputer, os.path.join(SAVED_MODELS_DIR, 'price_feature_imputer.joblib'))
    print(f"Imputer fitted and saved in {time.time()-t_imp:.2f}s.")

    X_train_imp = pd.DataFrame(imputer.transform(X_train), columns=feature_cols)
    X_val_imp = pd.DataFrame(imputer.transform(X_val), columns=feature_cols)
    X_test_imp = pd.DataFrame(imputer.transform(X_test), columns=feature_cols)

    # Models definition
    models = {
        'Ridge Regression': {
            'needs_imputed': True,
            'model': Pipeline([
                ('scaler', StandardScaler()),
                ('ridge', Ridge(alpha=100.0, random_state=42))
            ]),
            'desc': 'Standardized Ridge Regression (L2 regularization, alpha=100.0)'
        },
        'Decision Tree Regressor': {
            'needs_imputed': True,
            'model': DecisionTreeRegressor(max_depth=14, min_samples_leaf=25, random_state=42),
            'desc': 'Single CART Decision Tree Regressor (max_depth=14, min_samples_leaf=25)'
        },
        'Random Forest Regressor': {
            'needs_imputed': True,
            # Bagging with subsample max_samples=250,000 for high computational & memory efficiency across 2.85M records
            'model': RandomForestRegressor(
                n_estimators=80,
                max_depth=18,
                max_samples=250000,
                min_samples_leaf=10,
                n_jobs=-1,
                random_state=42
            ),
            'desc': 'Random Forest Ensemble (80 trees, max_depth=18, subsampled max_samples=250k)'
        },
        'XGBoost Regressor': {
            'needs_imputed': False, # XGBoost natively supports missing values
            'model': XGBRegressor(
                n_estimators=300,
                max_depth=8,
                learning_rate=0.08,
                subsample=0.8,
                colsample_bytree=0.8,
                tree_method='hist',
                random_state=42,
                n_jobs=-1
            ),
            'desc': 'Extreme Gradient Boosting (300 hist trees, depth=8, lr=0.08, native NaN handling)'
        },
        'LightGBM Regressor': {
            'needs_imputed': False, # LightGBM natively supports missing values
            'model': LGBMRegressor(
                n_estimators=300,
                max_depth=8,
                num_leaves=63,
                learning_rate=0.08,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                n_jobs=-1,
                verbose=-1
            ),
            'desc': 'Light Gradient Boosting Machine (300 leaf-wise trees, depth=8, lr=0.08, native NaN)'
        },
        'CatBoost Regressor': {
            'needs_imputed': True, # Pass median-imputed data to CatBoost for fast C++ execution
            'model': CatBoostRegressor(
                iterations=400,
                depth=7,
                learning_rate=0.1,
                random_seed=42,
                verbose=False,
                thread_count=-1
            ),
            'desc': 'CatBoost Regressor with symmetric trees (400 iterations, depth=7, lr=0.1)'
        }
    }

    results = {
        'pipeline': 'Crop Price Advanced ML Models',
        'target': 'Modal_Price',
        'units': 'Rs./Quintal',
        'train_samples': len(df_train),
        'val_samples': len(df_val),
        'test_samples': len(df_test),
        'test_known_market_samples': int(known_mask.sum()),
        'test_unseen_market_samples': int(unseen_mask.sum()),
        'models': {}
    }

    print("\n" + "-" * 80)
    print("BEGINNING TRAINING OF 6 PRICE PREDICTION ALGORITHMS (2.85M TRAIN ROWS)")
    print("-" * 80)

    for name, config in models.items():
        print(f"\n--- Training: {name} ---")
        t0 = time.time()
        mem_start = get_memory_usage_mb()

        model_obj = config['model']
        X_tr = X_train_imp if config['needs_imputed'] else X_train
        X_v = X_val_imp if config['needs_imputed'] else X_val
        X_te = X_test_imp if config['needs_imputed'] else X_test

        try:
            model_obj.fit(X_tr, y_train)
            train_time = time.time() - t0
            mem_used = get_memory_usage_mb() - mem_start

            # Predictions
            y_pred_val = model_obj.predict(X_v)
            y_pred_test = model_obj.predict(X_te)

            # Domain constraint: Prices in mandis cannot be negative
            y_pred_val = np.clip(y_pred_val, a_min=0.0, a_max=None)
            y_pred_test = np.clip(y_pred_test, a_min=0.0, a_max=None)

            # Metrics
            val_metrics = calculate_metrics(y_val, y_pred_val)
            test_overall = calculate_metrics(y_test, y_pred_test)

            # Subsets on Test set: Known vs Unseen Markets
            test_known = calculate_metrics(y_test[known_mask], y_pred_test[known_mask])
            test_unseen = calculate_metrics(y_test[unseen_mask], y_pred_test[unseen_mask]) if unseen_mask.sum() > 0 else None

            print(f"Training completed in {train_time:.2f}s | Peak RSS delta: {mem_used:.2f} MB")
            print(f"  Validation   -> MAE: Rs. {val_metrics['mae']:.2f}/Qtl | RMSE: {val_metrics['rmse']:.2f} | R2: {val_metrics['r2']:.4f} | WAPE: {val_metrics['wape']:.2f}%")
            print(f"  Test Overall -> MAE: Rs. {test_overall['mae']:.2f}/Qtl | RMSE: {test_overall['rmse']:.2f} | R2: {test_overall['r2']:.4f} | WAPE: {test_overall['wape']:.2f}%")
            print(f"  Test Known   -> MAE: Rs. {test_known['mae']:.2f}/Qtl | RMSE: {test_known['rmse']:.2f} | R2: {test_known['r2']:.4f} | WAPE: {test_known['wape']:.2f}%")
            if test_unseen:
                print(f"  Test Unseen  -> MAE: Rs. {test_unseen['mae']:.2f}/Qtl | RMSE: {test_unseen['rmse']:.2f} | R2: {test_unseen['r2']:.4f} | WAPE: {test_unseen['wape']:.2f}%")

            # Serialize model artifact
            slug = name.lower().replace(' ', '_').replace('(', '').replace(')', '')
            model_filename = f"price_{slug}.joblib"
            model_save_path = os.path.join(SAVED_MODELS_DIR, model_filename)
            joblib.dump(model_obj, model_save_path)
            print(f"  Saved model artifact: {model_save_path}")

            results['models'][name] = {
                'status': 'SUCCESS',
                'description': config['desc'],
                'training_time_seconds': round(train_time, 2),
                'memory_rss_delta_mb': round(mem_used, 2),
                'saved_model_path': model_save_path,
                'validation_metrics': val_metrics,
                'test_metrics': {
                    'overall': test_overall,
                    'known_markets': test_known,
                    'unseen_markets': test_unseen
                }
            }

        except Exception as e:
            print(f"ERROR training {name}: {str(e)}")
            results['models'][name] = {
                'status': 'FAILED',
                'description': config['desc'],
                'error': str(e)
            }

    # Save results to JSON
    results_path = os.path.join(RESULTS_DIR, 'crop_price_model_metrics.json')
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)

    total_time = time.time() - start_all
    print("\n" + "=" * 80)
    print(f"CROP PRICE MODEL TRAINING COMPLETE IN {total_time:.2f}s ({total_time/60:.2f} min)")
    print(f"Metrics saved to: {results_path}")
    print("=" * 80)

if __name__ == '__main__':
    run_crop_price_training()
