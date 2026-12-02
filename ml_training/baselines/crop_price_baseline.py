import os
import json
import time
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATASET_PATH = os.path.join('datasets', 'processed', 'mandi_prices_selected_crops.parquet')
RESULTS_DIR = os.path.join('ml_training', 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)
OUTPUT_METRICS_PATH = os.path.join(RESULTS_DIR, 'crop_price_baseline_metrics.json')

def run_crop_price_baseline():
    print("=" * 80)
    print("FARMSATHI PRO: PIPELINE 2 — CROP PRICE BASELINES (PERSISTENCE & 14-DAY ROLLING)")
    print("=" * 80)

    t0 = time.time()
    print(f"Loading dataset: {DATASET_PATH}...")
    columns = [
        'State', 'District', 'Market', 'Commodity', 'Variety', 'Grade', 'Year',
        'Arrival_Date', 'Modal_Price'
    ]
    df = pd.read_parquet(DATASET_PATH, columns=columns)
    df['Arrival_Date'] = pd.to_datetime(df['Arrival_Date'])
    print(f"Loaded {len(df):,} records in {time.time()-t0:.2f}s.")

    # Chronological Split Definitions
    # Training: up to 2025-08-31
    # Validation: 2025-09-01 to 2025-12-31
    # Testing: 2026-01-01 to 2026-04-20
    val_start = pd.to_datetime('2025-09-01')
    val_end = pd.to_datetime('2025-12-31')
    test_start = pd.to_datetime('2026-01-01')
    test_end = pd.to_datetime('2026-04-20')

    group_cols = ['State', 'District', 'Market', 'Commodity', 'Variety', 'Grade', 'Year']

    print("\nSorting records by grouping keys and Arrival_Date...")
    t1 = time.time()
    df = df.sort_values(group_cols + ['Arrival_Date']).reset_index(drop=True)
    print(f"Sorted in {time.time()-t1:.2f}s.")

    # BASELINE A: Previous Observed Price (Persistence)
    print("\nCalculating Baseline A (Previous Observed Price with strict .shift(1))...")
    t2 = time.time()
    df['Pred_Persistence'] = df.groupby(group_cols)['Modal_Price'].shift(1)
    print(f"Baseline A calculated in {time.time()-t2:.2f}s.")

    # BASELINE B: 14-Calendar-Day Rolling Average (closed='left')
    print("\nCalculating Baseline B (14-Calendar-Day Rolling Average with closed='left')...")
    t3 = time.time()
    # Using closed='left' on datetime index strictly looks at (t - 14D, t) excluding date t
    rolling_series = (
        df.set_index('Arrival_Date')
        .groupby(group_cols)['Modal_Price']
        .rolling('14D', closed='left')
        .mean()
    )
    df['Pred_Rolling_14D'] = rolling_series.values
    print(f"Baseline B calculated in {time.time()-t3:.2f}s.")

    # Split into Train, Val, Test masks
    val_mask = (df['Arrival_Date'] >= val_start) & (df['Arrival_Date'] <= val_end)
    test_mask = (df['Arrival_Date'] >= test_start) & (df['Arrival_Date'] <= test_end)
    train_mask = df['Arrival_Date'] < val_start

    df_val = df[val_mask].copy()
    df_test = df[test_mask].copy()

    total_train = int(train_mask.sum())
    total_val = len(df_val)
    total_test = len(df_test)
    print(f"\nDataset Splits: Train={total_train:,}, Val={total_val:,}, Test={total_test:,}")

    # Metrics evaluation helper
    def evaluate_baseline(y_true, y_pred, name):
        valid = ~np.isnan(y_pred)
        n_covered = int(valid.sum())
        n_total = len(y_true)
        coverage_pct = (n_covered / n_total) * 100 if n_total > 0 else 0.0

        if n_covered == 0:
            return {
                'name': name,
                'total_records': n_total,
                'covered_records': 0,
                'coverage_pct': 0.0,
                'mae': None,
                'rmse': None,
                'r2': None,
                'wape': None
            }

        yt = y_true[valid]
        yp = y_pred[valid]

        mae = float(mean_absolute_error(yt, yp))
        rmse = float(np.sqrt(mean_squared_error(yt, yp)))
        r2 = float(r2_score(yt, yp))
        sum_yt = float(np.sum(yt))
        wape = float((np.sum(np.abs(yt - yp)) / sum_yt) * 100) if sum_yt > 0 else None

        return {
            'name': name,
            'total_records': n_total,
            'covered_records': n_covered,
            'coverage_pct': coverage_pct,
            'mae': mae,
            'rmse': rmse,
            'r2': r2,
            'wape': wape
        }

    # Evaluate Validation Set
    val_persist = evaluate_baseline(df_val['Modal_Price'].values, df_val['Pred_Persistence'].values, 'Baseline A: Persistence (Lag-1)')
    val_rolling = evaluate_baseline(df_val['Modal_Price'].values, df_val['Pred_Rolling_14D'].values, 'Baseline B: 14-Day Rolling Average')

    # Evaluate Test Set
    test_persist = evaluate_baseline(df_test['Modal_Price'].values, df_test['Pred_Persistence'].values, 'Baseline A: Persistence (Lag-1)')
    test_rolling = evaluate_baseline(df_test['Modal_Price'].values, df_test['Pred_Rolling_14D'].values, 'Baseline B: 14-Day Rolling Average')

    print("\n" + "="*80)
    print("VALIDATION SET RESULTS (Sep 1, 2025 to Dec 31, 2025)")
    print("="*80)
    print(f"Total Validation Records: {total_val:,}")
    print("\n--- Baseline A: Persistence (Previous Observed Price) ---")
    print(f"  Coverage: {val_persist['covered_records']:,} / {val_persist['total_records']:,} ({val_persist['coverage_pct']:.2f}%)")
    print(f"  MAE     : Rs. {val_persist['mae']:.2f}/Quintal")
    print(f"  RMSE    : Rs. {val_persist['rmse']:.2f}/Quintal")
    print(f"  R^2     : {val_persist['r2']:.4f}")
    print(f"  WAPE    : {val_persist['wape']:.2f}%")

    print("\n--- Baseline B: 14-Calendar-Day Rolling Average ---")
    print(f"  Coverage: {val_rolling['covered_records']:,} / {val_rolling['total_records']:,} ({val_rolling['coverage_pct']:.2f}%)")
    print(f"  MAE     : Rs. {val_rolling['mae']:.2f}/Quintal")
    print(f"  RMSE    : Rs. {val_rolling['rmse']:.2f}/Quintal")
    print(f"  R^2     : {val_rolling['r2']:.4f}")
    print(f"  WAPE    : {val_rolling['wape']:.2f}%")

    print("\n" + "="*80)
    print("TEST SET RESULTS (Jan 1, 2026 to Apr 20, 2026)")
    print("="*80)
    print(f"Total Test Records: {total_test:,}")
    print("\n--- Baseline A: Persistence (Previous Observed Price) ---")
    print(f"  Coverage: {test_persist['covered_records']:,} / {test_persist['total_records']:,} ({test_persist['coverage_pct']:.2f}%)")
    print(f"  MAE     : Rs. {test_persist['mae']:.2f}/Quintal")
    print(f"  RMSE    : Rs. {test_persist['rmse']:.2f}/Quintal")
    print(f"  R^2     : {test_persist['r2']:.4f}")
    print(f"  WAPE    : {test_persist['wape']:.2f}%")

    print("\n--- Baseline B: 14-Calendar-Day Rolling Average ---")
    print(f"  Coverage: {test_rolling['covered_records']:,} / {test_rolling['total_records']:,} ({test_rolling['coverage_pct']:.2f}%)")
    print(f"  MAE     : Rs. {test_rolling['mae']:.2f}/Quintal")
    print(f"  RMSE    : Rs. {test_rolling['rmse']:.2f}/Quintal")
    print(f"  R^2     : {test_rolling['r2']:.4f}")
    print(f"  WAPE    : {test_rolling['wape']:.2f}%")

    results = {
        'pipeline': 'Crop Price Baselines',
        'target': 'Modal_Price (Rs./Quintal)',
        'group_keys': group_cols,
        'splits': {
            'train_range': 'Up to 2025-08-31',
            'train_count': total_train,
            'val_range': '2025-09-01 to 2025-12-31',
            'val_count': total_val,
            'test_range': '2026-01-01 to 2026-04-20',
            'test_count': total_test
        },
        'validation_metrics': {
            'persistence': val_persist,
            'rolling_14d': val_rolling
        },
        'test_metrics': {
            'persistence': test_persist,
            'rolling_14d': test_rolling
        }
    }

    with open(OUTPUT_METRICS_PATH, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)

    print(f"\nCrop Price Baseline metrics written to: {OUTPUT_METRICS_PATH}")
    return results

if __name__ == '__main__':
    run_crop_price_baseline()
