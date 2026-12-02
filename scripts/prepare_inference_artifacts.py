import os
import re
import json
import pandas as pd
import numpy as np

FEATURES_DIR = os.path.join('ml_training', 'features')
SAVED_MODELS_DIR = os.path.join('ml_training', 'saved_models')
os.makedirs(SAVED_MODELS_DIR, exist_ok=True)

YIELD_TRAIN_PATH = os.path.join(FEATURES_DIR, 'crop_yield_train.parquet')
PRICE_TRAIN_PATH = os.path.join(FEATURES_DIR, 'crop_price_train.parquet')

def prepare_artifacts():
    print("="*80)
    print("PREPARING PHASE 4 BACKEND INFERENCE ARTIFACTS")
    print("="*80)

    # 1. Yield Categorical Encoders
    print("Loading crop_yield_train.parquet for categorical encoders...")
    df_y = pd.read_parquet(YIELD_TRAIN_PATH)
    yield_cat_cols = ['State', 'District', 'Season', 'Crop', 'Crop_Group']
    yield_encoders = {}
    for col in yield_cat_cols:
        cats = sorted(df_y[col].dropna().unique().tolist())
        mapping = {cat: idx for idx, cat in enumerate(cats)}
        yield_encoders[col] = {
            'categories': cats,
            'mapping': mapping,
            'unknown_code': -1
        }
        print(f"  Yield {col:<12}: {len(cats):>4} categories")

    yield_enc_path = os.path.join(SAVED_MODELS_DIR, 'yield_categorical_encoders.json')
    with open(yield_enc_path, 'w', encoding='utf-8') as f:
        json.dump(yield_encoders, f, indent=2)
    print(f"Saved: {yield_enc_path}")

    # 2. Yield District-Crop-Season Historical Area Baseline Table (Training data ONLY)
    print("\nComputing District-Crop-Season Historical Area Baseline (Training Data ONLY)...")
    area_baseline = (
        df_y.groupby(['State', 'District', 'Crop', 'Season'])['Area_Hectares']
        .agg(['count', 'median', 'mean'])
        .reset_index()
        .rename(columns={'count': 'Historical_Records', 'median': 'District_Median_Area_Ha', 'mean': 'District_Mean_Area_Ha'})
    )
    # Also national/crop level fallback
    crop_area_fallback = (
        df_y.groupby(['Crop', 'Season'])['Area_Hectares']
        .median()
        .reset_index()
        .rename(columns={'Area_Hectares': 'Crop_Season_Median_Area_Ha'})
    )
    yield_area_path = os.path.join(SAVED_MODELS_DIR, 'yield_district_area_baseline.parquet')
    area_baseline.to_parquet(yield_area_path, index=False)
    print(f"Saved {len(area_baseline):,} district area baselines to: {yield_area_path}")

    # 3. Price Categorical Encoders
    print("\nLoading crop_price_train.parquet for categorical encoders...")
    df_p = pd.read_parquet(PRICE_TRAIN_PATH, columns=['State', 'District', 'Market', 'Commodity', 'Variety', 'Grade', 'Season'])
    price_cat_cols = ['State', 'District', 'Market', 'Commodity', 'Variety', 'Grade', 'Season']
    price_encoders = {}
    for col in price_cat_cols:
        cats = sorted(df_p[col].dropna().unique().tolist())
        mapping = {cat: idx for idx, cat in enumerate(cats)}
        price_encoders[col] = {
            'categories': cats,
            'mapping': mapping,
            'unknown_code': -1
        }
        print(f"  Price {col:<12}: {len(cats):>4} categories")

    # Add normalized market mapping
    def norm_market(m):
        return re.sub(r'\s+APMC\b', '', str(m).strip(), flags=re.I).strip()

    norm_market_to_code = {}
    for orig_market, code in price_encoders['Market']['mapping'].items():
        nm = norm_market(orig_market)
        if nm not in norm_market_to_code:
            norm_market_to_code[nm] = code

    price_encoders['Market_Normalized'] = {
        'mapping': norm_market_to_code,
        'count': len(norm_market_to_code)
    }
    print(f"  Price Market_Normalized: {len(norm_market_to_code):>4} unique normalized mappings")

    price_enc_path = os.path.join(SAVED_MODELS_DIR, 'price_categorical_encoders.json')
    with open(price_enc_path, 'w', encoding='utf-8') as f:
        json.dump(price_encoders, f, indent=2)
    print(f"Saved: {price_enc_path}")

    # 4. District-Season-Commodity Price Fallback Table (8,732 entries, Training Data ONLY)
    print("\nComputing District-Season-Commodity Price Fallback Table (Training Data ONLY)...")
    df_p_full = pd.read_parquet(PRICE_TRAIN_PATH, columns=['District', 'Season', 'Commodity', 'Modal_Price'])
    price_fallback = (
        df_p_full.groupby(['District', 'Season', 'Commodity'])['Modal_Price']
        .agg(['count', 'median', 'mean', 'std'])
        .reset_index()
        .rename(columns={'count': 'Training_Observations', 'median': 'Fallback_Median_Price', 'mean': 'Fallback_Mean_Price'})
    )
    price_fallback_path = os.path.join(SAVED_MODELS_DIR, 'price_district_season_fallback.parquet')
    price_fallback.to_parquet(price_fallback_path, index=False)
    print(f"Saved {len(price_fallback):,} price fallback entries to: {price_fallback_path}")

    print("\nAll inference artifacts prepared successfully.")

if __name__ == '__main__':
    prepare_artifacts()
