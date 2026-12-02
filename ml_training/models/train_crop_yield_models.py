import os
import sys
import time
import json
import psutil
import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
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

TRAIN_PATH = os.path.join(FEATURES_DIR, 'crop_yield_train.parquet')
VAL_PATH = os.path.join(FEATURES_DIR, 'crop_yield_val.parquet')
TEST_PATH = os.path.join(FEATURES_DIR, 'crop_yield_test.parquet')

TARGET_COL = 'Crop_Yield_MT_per_Hectare'

def get_memory_usage_mb():
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 * 1024)

def calculate_metrics(y_true, y_pred):
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    # Crop yield actuals are positive
    denom = float(np.sum(np.abs(y_true)))
    wape = float(np.sum(np.abs(y_true - y_pred)) / denom * 100) if denom > 0 else None
    return {'mae': mae, 'rmse': rmse, 'r2': r2, 'wape': wape}

def run_crop_yield_training():
    print("=" * 80)
    print("FARMSATHI PRO: PIPELINE 1 — ADVANCED CROP YIELD MODEL TRAINING")
    print("=" * 80)
    start_all = time.time()

    print(f"Loading datasets from {FEATURES_DIR}...")
    df_train = pd.read_parquet(TRAIN_PATH)
    df_val = pd.read_parquet(VAL_PATH)
    df_test = pd.read_parquet(TEST_PATH)

    print(f"Train samples (1997-2011): {len(df_train):,}")
    print(f"Val samples   (2012-2013): {len(df_val):,}")
    print(f"Test samples  (2014)     : {len(df_test):,}")

    # Tree feature set
    tree_features = [
        'State_Code',
        'District_Code',
        'Season_Code',
        'Crop_Code',
        'Crop_Group_Code',
        'Is_Vegetable_Group',
        'Crop_Year',
        'Trend_Index',
        'Area_Hectares_Log'
    ]

    X_train_tree = df_train[tree_features].copy()
    y_train = df_train[TARGET_COL].values

    X_val_tree = df_val[tree_features].copy()
    y_val = df_val[TARGET_COL].values

    X_test_tree = df_test[tree_features].copy()
    y_test = df_test[TARGET_COL].values

    # Preprocessor for Linear Regression (Ridge)
    # Using categorical strings with OneHotEncoder (handle_unknown='ignore') + scaled numericals
    linear_cat_cols = ['State', 'Crop', 'Season', 'Crop_Group']
    linear_num_cols = ['Trend_Index', 'Area_Hectares_Log', 'Is_Vegetable_Group']
    
    linear_preprocessor = ColumnTransformer(
        transformers=[
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), linear_cat_cols),
            ('num', StandardScaler(), linear_num_cols)
        ]
    )
    ridge_pipeline = Pipeline([
        ('prep', linear_preprocessor),
        ('model', Ridge(alpha=10.0, random_state=42))
    ])

    # Model specifications
    models = {
        'Ridge Regression': {
            'type': 'pipeline',
            'model': ridge_pipeline,
            'is_tree': False,
            'desc': 'L2 Regularized Linear Regression with One-Hot Encoded geography/crop and scaled trend'
        },
        'Decision Tree Regressor': {
            'type': 'sklearn',
            'model': DecisionTreeRegressor(max_depth=12, min_samples_leaf=10, random_state=42),
            'is_tree': True,
            'desc': 'Single CART Decision Tree Regressor (max_depth=12, min_samples_leaf=10)'
        },
        'Random Forest Regressor': {
            'type': 'sklearn',
            'model': RandomForestRegressor(n_estimators=100, max_depth=18, min_samples_leaf=4, n_jobs=-1, random_state=42),
            'is_tree': True,
            'desc': 'Random Forest Ensemble (100 estimators, max_depth=18, parallelized)'
        },
        'XGBoost Regressor': {
            'type': 'xgboost',
            'model': XGBRegressor(
                n_estimators=250,
                max_depth=8,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                tree_method='hist',
                random_state=42,
                n_jobs=-1
            ),
            'is_tree': True,
            'desc': 'Extreme Gradient Boosting (250 hist trees, depth=8, lr=0.05)'
        },
        'LightGBM Regressor': {
            'type': 'lightgbm',
            'model': LGBMRegressor(
                n_estimators=250,
                max_depth=8,
                num_leaves=63,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                n_jobs=-1,
                verbose=-1
            ),
            'is_tree': True,
            'desc': 'Light Gradient Boosting Machine (250 leaf-wise trees, depth=8, lr=0.05)'
        },
        'CatBoost Regressor': {
            'type': 'catboost',
            'model': CatBoostRegressor(
                iterations=350,
                depth=7,
                learning_rate=0.08,
                random_seed=42,
                verbose=False,
                thread_count=-1
            ),
            'is_tree': True,
            'desc': 'CatBoost Regressor with symmetric trees (350 iterations, depth=7, lr=0.08)'
        }
    }

    results = {
        'pipeline': 'Crop Yield Advanced ML Models',
        'target': 'Crop_Yield_MT_per_Hectare',
        'units': 'MT/ha',
        'train_samples': len(df_train),
        'val_samples': len(df_val),
        'test_samples': len(df_test),
        'models': {}
    }

    print("\n" + "-" * 80)
    print("BEGINNING TRAINING OF 6 ALGORITHMS")
    print("-" * 80)

    for name, config in models.items():
        print(f"\n--- Training: {name} ---")
        t0 = time.time()
        mem_start = get_memory_usage_mb()

        model_obj = config['model']

        try:
            if not config['is_tree']:
                # Ridge uses raw dataframe with categorical strings + numericals
                model_obj.fit(df_train, y_train)
                y_pred_val = model_obj.predict(df_val)
                y_pred_test = model_obj.predict(df_test)
            else:
                model_obj.fit(X_train_tree, y_train)
                y_pred_val = model_obj.predict(X_val_tree)
                y_pred_test = model_obj.predict(X_test_tree)

            train_time = time.time() - t0
            mem_used = get_memory_usage_mb() - mem_start

            # Enforce non-negative yield prediction (physical domain constraint)
            y_pred_val = np.clip(y_pred_val, a_min=0.0, a_max=None)
            y_pred_test = np.clip(y_pred_test, a_min=0.0, a_max=None)

            val_metrics = calculate_metrics(y_val, y_pred_val)
            test_metrics = calculate_metrics(y_test, y_pred_test)

            print(f"Training completed in {train_time:.2f}s | Peak RSS delta: {mem_used:.2f} MB")
            print(f"  Validation -> MAE: {val_metrics['mae']:.4f} MT/ha | RMSE: {val_metrics['rmse']:.4f} MT/ha | R2: {val_metrics['r2']:.4f} | WAPE: {val_metrics['wape']:.2f}%")
            print(f"  Holdout Test -> MAE: {test_metrics['mae']:.4f} MT/ha | RMSE: {test_metrics['rmse']:.4f} MT/ha | R2: {test_metrics['r2']:.4f} | WAPE: {test_metrics['wape']:.2f}%")

            # Serialize model
            slug = name.lower().replace(' ', '_').replace('(', '').replace(')', '')
            model_filename = f"yield_{slug}.joblib"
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
                'test_metrics': test_metrics
            }

        except Exception as e:
            print(f"ERROR training {name}: {str(e)}")
            results['models'][name] = {
                'status': 'FAILED',
                'description': config['desc'],
                'error': str(e)
            }

    # Save all results to JSON
    results_path = os.path.join(RESULTS_DIR, 'crop_yield_model_metrics.json')
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)

    total_time = time.time() - start_all
    print("\n" + "=" * 80)
    print(f"CROP YIELD MODEL TRAINING COMPLETE IN {total_time:.2f}s")
    print(f"Metrics saved to: {results_path}")
    print("=" * 80)

if __name__ == '__main__':
    run_crop_yield_training()
