import os
import json
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Paths
DATASET_PATH = os.path.join('datasets', 'processed', 'crop_yield_cleaned.parquet')
RESULTS_DIR = os.path.join('ml_training', 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)
METRICS_OUTPUT_PATH = os.path.join(RESULTS_DIR, 'crop_yield_baseline_metrics.json')

def run_crop_yield_baseline():
    print("=" * 80)
    print("FARMSATHI PRO: PIPELINE 1 — CROP YIELD BASELINE (HIERARCHICAL MEDIAN)")
    print("=" * 80)

    print(f"Loading dataset: {DATASET_PATH}...")
    df = pd.read_parquet(DATASET_PATH)
    print(f"Total rows: {len(df):,}, Columns: {df.shape[1]}")

    # Temporal Splits
    train_mask = df['Crop_Year'] <= 2011
    val_mask = df['Crop_Year'].isin([2012, 2013])
    test_mask = df['Crop_Year'] == 2014

    df_train_all = df[train_mask].copy()
    df_val_all = df[val_mask].copy()
    df_test_all = df[test_mask].copy()

    print(f"Total Splits -> Train (1997-2011): {len(df_train_all):,}, Val (2012-2013): {len(df_val_all):,}, Test (2014): {len(df_test_all):,}")

    # Positive-production records requirement
    train_pos_mask = df_train_all['Crop_Yield_MT_per_Hectare'] > 0
    val_pos_mask = df_val_all['Crop_Yield_MT_per_Hectare'] > 0
    test_pos_mask = df_test_all['Crop_Yield_MT_per_Hectare'] > 0

    df_train = df_train_all[train_pos_mask].copy()
    df_val = df_val_all[val_pos_mask].copy()
    df_test = df_test_all[test_pos_mask].copy()

    print(f"Positive-Yield Records -> Train: {len(df_train):,} ({train_pos_mask.sum()/len(df_train_all)*100:.2f}%), "
          f"Val: {len(df_val):,} ({val_pos_mask.sum()/len(df_val_all)*100:.2f}%), "
          f"Test: {len(df_test):,} ({test_pos_mask.sum()/len(df_test_all)*100:.2f}%)")

    # Training-only hierarchical medians
    target_col = 'Crop_Yield_MT_per_Hectare'

    # Level 1: District + Crop
    level1_series = df_train.groupby(['District', 'Crop'])[target_col].median()
    level1_lookup = level1_series.to_dict()

    # Level 2: State + Crop
    level2_series = df_train.groupby(['State', 'Crop'])[target_col].median()
    level2_lookup = level2_series.to_dict()

    # Level 3: National + Crop
    level3_series = df_train.groupby('Crop')[target_col].median()
    level3_lookup = level3_series.to_dict()

    # Level 4: Global Median
    level4_global = float(df_train[target_col].median())

    print(f"Hierarchical Lookup Tables Built from Training Data (1997-2011):")
    print(f"  Level 1 (District + Crop): {len(level1_lookup):,} combinations")
    print(f"  Level 2 (State + Crop)   : {len(level2_lookup):,} combinations")
    print(f"  Level 3 (National + Crop): {len(level3_lookup):,} crops")
    print(f"  Level 4 (Global Median)  : {level4_global:.4f} MT/ha")

    # Prediction Function with Fallback Tracking
    def predict_hierarchical(data_split):
        preds = []
        fallback_counts = {
            'Level 1: District+Crop': 0,
            'Level 2: State+Crop': 0,
            'Level 3: National+Crop': 0,
            'Level 4: Global Median': 0
        }
        levels_assigned = []

        for idx, row in data_split.iterrows():
            d_key = (row['District'], row['Crop'])
            s_key = (row['State'], row['Crop'])
            c_key = row['Crop']

            if d_key in level1_lookup:
                preds.append(level1_lookup[d_key])
                fallback_counts['Level 1: District+Crop'] += 1
                levels_assigned.append('Level 1')
            elif s_key in level2_lookup:
                preds.append(level2_lookup[s_key])
                fallback_counts['Level 2: State+Crop'] += 1
                levels_assigned.append('Level 2')
            elif c_key in level3_lookup:
                preds.append(level3_lookup[c_key])
                fallback_counts['Level 3: National+Crop'] += 1
                levels_assigned.append('Level 3')
            else:
                preds.append(level4_global)
                fallback_counts['Level 4: Global Median'] += 1
                levels_assigned.append('Level 4')

        data_split = data_split.copy()
        data_split['Yield_Pred_Baseline'] = preds
        data_split['Fallback_Level'] = levels_assigned
        return data_split, fallback_counts

    # Evaluate Validation Set
    df_val_res, val_fallback = predict_hierarchical(df_val)
    y_val_true = df_val_res[target_col].values
    y_val_pred = df_val_res['Yield_Pred_Baseline'].values

    val_mae = float(mean_absolute_error(y_val_true, y_val_pred))
    val_rmse = float(np.sqrt(mean_squared_error(y_val_true, y_val_pred)))
    val_r2 = float(r2_score(y_val_true, y_val_pred))

    # Evaluate Test Set
    df_test_res, test_fallback = predict_hierarchical(df_test)
    y_test_true = df_test_res[target_col].values
    y_test_pred = df_test_res['Yield_Pred_Baseline'].values

    test_mae = float(mean_absolute_error(y_test_true, y_test_pred))
    test_rmse = float(np.sqrt(mean_squared_error(y_test_true, y_test_pred)))
    test_r2 = float(r2_score(y_test_true, y_test_pred))

    print("\n" + "-"*60)
    print("VALIDATION SET RESULTS (2012-2013)")
    print("-"*60)
    print(f"  Sample Count: {len(df_val):,}")
    print(f"  MAE         : {val_mae:.4f} MT/ha")
    print(f"  RMSE        : {val_rmse:.4f} MT/ha")
    print(f"  R^2         : {val_r2:.4f}")
    print("  Fallback Level Breakdown:")
    for lvl, cnt in val_fallback.items():
        print(f"    - {lvl:<25}: {cnt:>5,d} ({cnt/len(df_val)*100:>5.2f}%)")

    print("\n" + "-"*60)
    print("TEST SET RESULTS (2014)")
    print("-"*60)
    print(f"  Sample Count: {len(df_test):,}")
    print(f"  MAE         : {test_mae:.4f} MT/ha")
    print(f"  RMSE        : {test_rmse:.4f} MT/ha")
    print(f"  R^2         : {test_r2:.4f}")
    print("  Fallback Level Breakdown:")
    for lvl, cnt in test_fallback.items():
        print(f"    - {lvl:<25}: {cnt:>5,d} ({cnt/len(df_test)*100:>5.2f}%)")

    # Compile Results Dict
    results = {
        'pipeline': 'Crop Yield Baseline (Hierarchical Median)',
        'target': 'Crop_Yield_MT_per_Hectare',
        'train_years': '1997-2011',
        'val_years': '2012-2013',
        'test_years': '2014',
        'train_samples': len(df_train),
        'val_samples': len(df_val),
        'test_samples': len(df_test),
        'val_metrics': {
            'mae': val_mae,
            'rmse': val_rmse,
            'r2': val_r2,
            'fallback_breakdown': val_fallback
        },
        'test_metrics': {
            'mae': test_mae,
            'rmse': test_rmse,
            'r2': test_r2,
            'fallback_breakdown': test_fallback
        }
    }

    with open(METRICS_OUTPUT_PATH, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)

    print(f"\nMetrics successfully written to: {METRICS_OUTPUT_PATH}")
    return results

if __name__ == '__main__':
    run_crop_yield_baseline()
