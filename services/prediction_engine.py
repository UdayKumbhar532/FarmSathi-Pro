"""
FarmSathi Pro – Backend Machine Learning Prediction Engine
===========================================================
Production inference service connecting frontend interfaces to Phase 3 trained models:
  1. Crop Yield: XGBoost Regressor (yield_xgboost_regressor.joblib)
  2. Crop Price: LightGBM Regressor (price_lightgbm_regressor.joblib)

Strict Architectural Rules Enforced:
  - Model caching via @st.cache_resource for zero-redundancy RAM caching.
  - Strict feature ordering and name parity with Phase 3 training schemas.
  - APMC market name normalization (recovers 94.58% of APMC centers).
  - Explicit separation of district macro-acreage (model feature) vs user farm plot size (production multiplier).
  - Native NaN routing for LightGBM with zero forward-looking leakage.
  - Training-derived District-Season-Commodity median fallback lookup for boundary arrivals.
"""
from __future__ import annotations

import os
import re
import json
import hmac
import hashlib
import datetime
import functools
from typing import Any, Dict, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd

# Safe Streamlit cache_resource decorator (works inside and outside Streamlit context)
try:
    import streamlit as st
    cache_resource = st.cache_resource
except Exception:
    def cache_resource(func):
        return functools.lru_cache(maxsize=16)(func)

# Base Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAVED_MODELS_DIR = os.path.join(BASE_DIR, "ml_training", "saved_models")
FEATURES_DIR = os.path.join(BASE_DIR, "ml_training", "features")
MAX_TEXT_FIELD_LEN = 100

# Artifact Paths
YIELD_MODEL_PATH = os.path.join(SAVED_MODELS_DIR, "yield_xgboost_regressor.joblib")
PRICE_MODEL_PATH = os.path.join(SAVED_MODELS_DIR, "price_lightgbm_regressor.joblib")
YIELD_ENCODERS_PATH = os.path.join(SAVED_MODELS_DIR, "yield_categorical_encoders.json")
PRICE_ENCODERS_PATH = os.path.join(SAVED_MODELS_DIR, "price_categorical_encoders.json")
YIELD_AREA_BASELINE_PATH = os.path.join(SAVED_MODELS_DIR, "yield_district_area_baseline.parquet")
PRICE_FALLBACK_PATH = os.path.join(SAVED_MODELS_DIR, "price_district_season_fallback.parquet")
MODEL_HASH_MANIFEST_PATH = os.path.join(SAVED_MODELS_DIR, "model_artifact_hashes.json")


class ModelIntegrityError(RuntimeError):
    """Raised when a model artifact fails SHA-256 integrity or manifest checks."""

# 9 Approved Crops & Commodities
APPROVED_CROPS = [
    "Arhar/Tur",
    "Cotton(lint)",
    "Maize",
    "Onion",
    "Potato",
    "Rice",
    "Soyabean",
    "Tomato",
    "Wheat"
]

CROP_NAME_MAPPING = {
    "Arhar/Tur": "Arhar/Tur",
    "Arhar": "Arhar/Tur",
    "Tur": "Arhar/Tur",
    "Cotton": "Cotton(lint)",
    "Cotton(lint)": "Cotton(lint)",
    "Maize": "Maize",
    "Onion": "Onion",
    "Potato": "Potato",
    "Rice": "Rice",
    "Paddy": "Rice",
    "Soyabean": "Soyabean",
    "Soybean": "Soyabean",
    "Tomato": "Tomato",
    "Wheat": "Wheat"
}

COMMODITY_NAME_MAPPING = {
    "Arhar/Tur": "Arhar (Tur/Red Gram)(Whole)",
    "Arhar": "Arhar (Tur/Red Gram)(Whole)",
    "Arhar (Tur/Red Gram)(Whole)": "Arhar (Tur/Red Gram)(Whole)",
    "Cotton": "Cotton",
    "Cotton(lint)": "Cotton",
    "Maize": "Maize",
    "Onion": "Onion",
    "Potato": "Potato",
    "Rice": "Paddy (Dhan)(Common)",
    "Paddy": "Paddy (Dhan)(Common)",
    "Paddy (Dhan)(Common)": "Paddy (Dhan)(Common)",
    "Soyabean": "Soyabean",
    "Soybean": "Soyabean",
    "Tomato": "Tomato",
    "Wheat": "Wheat"
}

# Crop Group Mapping (Matches yield_categorical_encoders.json exact keys)
CROP_GROUP_MAP = {
    "Rice": "Cereals",
    "Wheat": "Cereals",
    "Maize": "Cereals",
    "Arhar/Tur": "Pulses",
    "Cotton(lint)": "Fiber Crops",
    "Soyabean": "Oilseeds",
    "Potato": "Vegetables",
    "Onion": "Vegetables",
    "Tomato": "Vegetables"
}

# Exact Feature Columns Expected by Models
YIELD_FEATURE_COLS = [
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

PRICE_FEATURE_COLS = [
    'State_Code',
    'District_Code',
    'Market_Code',
    'Commodity_Code',
    'Variety_Code',
    'Grade_Code',
    'Season_Code',
    'Year',
    'Month',
    'Day',
    'DayOfWeek',
    'DayOfYear',
    'Month_Sin',
    'Month_Cos',
    'DayOfYear_Sin',
    'DayOfYear_Cos',
    'Lag_1_Price',
    'Days_Since_Last_Arrival',
    'Rolling_7D_Price',
    'Rolling_14D_Price',
    'Rolling_30D_Price',
    'Price_Ratio_30D',
    'Has_Lag_1',
    'Has_Rolling_14D'
]


# ==============================================================================
# 1. ARTIFACT & MODEL VALIDATION & LOADING
# ==============================================================================

def validate_artifacts_exist() -> Dict[str, bool]:
    """Verify that all required trained models and metadata artifacts exist on disk."""
    artifacts = {
        "yield_model": os.path.exists(YIELD_MODEL_PATH),
        "price_model": os.path.exists(PRICE_MODEL_PATH),
        "yield_encoders": os.path.exists(YIELD_ENCODERS_PATH),
        "price_encoders": os.path.exists(PRICE_ENCODERS_PATH),
        "yield_area_baseline": os.path.exists(YIELD_AREA_BASELINE_PATH),
        "price_fallback_table": os.path.exists(PRICE_FALLBACK_PATH),
        "model_hash_manifest": os.path.exists(MODEL_HASH_MANIFEST_PATH),
    }
    missing = [k for k, exists in artifacts.items() if not exists]
    if missing:
        raise FileNotFoundError(
            f"Missing required Phase 3 model artifacts: {missing}. "
            f"Ensure ml_training/saved_models/ contains all trained weights and metadata."
        )
    return artifacts


def _compute_file_sha256(file_path: str) -> str:
    """Compute lowercase hexadecimal SHA-256 digest for a file on disk."""
    digest = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().lower()


def load_model_hash_manifest(manifest_path: Optional[str] = None) -> Dict[str, str]:
    """
    Load expected SHA-256 checksums from the controlled static manifest.
    Never regenerates or updates expected hashes at runtime.
    """
    path = os.path.abspath(manifest_path) if manifest_path else MODEL_HASH_MANIFEST_PATH
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model integrity manifest not found at: {path}")
    try:
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
    except Exception as exc:
        raise ModelIntegrityError(f"Failed to parse model integrity manifest '{path}': {exc}") from exc

    artifacts = payload.get("artifacts") if isinstance(payload, dict) else None
    if not isinstance(artifacts, dict):
        raise ModelIntegrityError(f"Invalid model integrity manifest structure in '{path}'.")

    parsed: Dict[str, str] = {}
    for key in ("yield_model", "price_model"):
        entry = artifacts.get(key)
        sha = entry.get("sha256") if isinstance(entry, dict) else None
        if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", sha.strip()):
            raise ModelIntegrityError(f"Missing or malformed SHA-256 entry for '{key}' in manifest.")
        parsed[key] = sha.strip().lower()
    return parsed


def verify_model_artifact_hash(
    artifact_key: str,
    model_path: str,
    manifest_path: Optional[str] = None,
) -> str:
    """
    Verify a .joblib artifact's SHA-256 hash against the static manifest prior
    to calling joblib.load().

    Security Note: SHA-256 verification detects accidental corruption and
    unauthorized post-build file alteration before unpickling, but does not
    make an untrusted pickle inherently safe if both artifact and manifest
    are compromised.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model artifact not found at: {model_path}")

    manifest = load_model_hash_manifest(manifest_path)
    if artifact_key not in manifest:
        raise ModelIntegrityError(f"Unexpected or unapproved model artifact key: '{artifact_key}'.")

    expected_sha = manifest[artifact_key]
    actual_sha = _compute_file_sha256(model_path)
    if not hmac.compare_digest(actual_sha, expected_sha):
        raise ModelIntegrityError(
            f"Model integrity verification failed for '{artifact_key}': SHA-256 mismatch "
            f"(expected {expected_sha[:12]}..., got {actual_sha[:12]}...). "
            f"Refusing to deserialize potentially altered artifact."
        )
    return actual_sha


@cache_resource
def load_yield_model() -> Any:
    """Verify SHA-256 integrity, then load and cache the XGBoost yield model."""
    verify_model_artifact_hash("yield_model", YIELD_MODEL_PATH)
    return joblib.load(YIELD_MODEL_PATH)


@cache_resource
def load_price_model() -> Any:
    """Verify SHA-256 integrity, then load and cache the LightGBM price model."""
    verify_model_artifact_hash("price_model", PRICE_MODEL_PATH)
    return joblib.load(PRICE_MODEL_PATH)


@cache_resource
def load_yield_encoders() -> Dict[str, Any]:
    """Load and cache categorical mappings for crop yield feature encoding."""
    if not os.path.exists(YIELD_ENCODERS_PATH):
        raise FileNotFoundError(f"Yield encoders not found at: {YIELD_ENCODERS_PATH}")
    with open(YIELD_ENCODERS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@cache_resource
def load_price_encoders() -> Dict[str, Any]:
    """Load and cache categorical mappings for crop price feature encoding."""
    if not os.path.exists(PRICE_ENCODERS_PATH):
        raise FileNotFoundError(f"Price encoders not found at: {PRICE_ENCODERS_PATH}")
    with open(PRICE_ENCODERS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@cache_resource
def load_yield_area_baseline() -> pd.DataFrame:
    """Load and cache District-Crop-Season historical acreage baseline table."""
    if not os.path.exists(YIELD_AREA_BASELINE_PATH):
        raise FileNotFoundError(f"Yield area baseline not found at: {YIELD_AREA_BASELINE_PATH}")
    return pd.read_parquet(YIELD_AREA_BASELINE_PATH)


@cache_resource
def load_price_fallback_table() -> pd.DataFrame:
    """Load and cache the 8,732 District-Season-Commodity training median fallback table."""
    if not os.path.exists(PRICE_FALLBACK_PATH):
        raise FileNotFoundError(f"Price fallback table not found at: {PRICE_FALLBACK_PATH}")
    return pd.read_parquet(PRICE_FALLBACK_PATH)


# ==============================================================================
# 2. NORMALIZATION & PREPROCESSING UTILITIES
# ==============================================================================

def normalize_apmc_name(market_name: str) -> str:
    """
    Normalize APMC market names by stripping trailing 'APMC' (case-insensitive)
    and condensing redundant whitespace. Recovers 94.58% of known APMCs.
    """
    if not isinstance(market_name, str):
        return ""
    norm = re.sub(r'\s+APMC\b', '', market_name.strip(), flags=re.IGNORECASE).strip()
    norm = re.sub(r'\s+', ' ', norm)
    return norm


def _lookup_code(mapping: Dict[str, int], value: str, unknown_code: int = -1) -> int:
    """Exact match lookup with case-insensitive fallback for encoder dictionaries."""
    if not isinstance(value, str):
        return unknown_code
    cleaned = re.sub(r'\s+', ' ', value.strip())
    if cleaned in mapping:
        return int(mapping[cleaned])
    lowered = cleaned.lower()
    for k, code in mapping.items():
        if k.strip().lower() == lowered:
            return int(code)
    return unknown_code


def _lookup_crop_name(raw_crop: str) -> Optional[str]:
    """Case-insensitive canonical lookup for 9 approved yield crops."""
    if not isinstance(raw_crop, str):
        return None
    cleaned = raw_crop.strip().lower()
    for k, v in CROP_NAME_MAPPING.items():
        if k.lower() == cleaned:
            return v
    return None


def _lookup_commodity_name(raw_comm: str) -> Optional[str]:
    """Case-insensitive canonical lookup for 9 approved mandi commodities."""
    if not isinstance(raw_comm, str):
        return None
    cleaned = raw_comm.strip().lower()
    for k, v in COMMODITY_NAME_MAPPING.items():
        if k.lower() == cleaned:
            return v
    return None


def _validate_text_field(
    value: Any,
    field_name: str,
    required: bool = True,
    max_len: int = MAX_TEXT_FIELD_LEN,
) -> str:
    """Validate string length, required presence, and absence of control chars."""
    if value is None:
        if required:
            raise ValueError(f"{field_name} is required and cannot be empty.")
        return ""
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a valid text string.")
    if any(ch in value for ch in ("\x00", "\r", "\n")):
        raise ValueError(f"{field_name} contains invalid control characters.")
    cleaned = value.strip()
    if required and not cleaned:
        raise ValueError(f"{field_name} is required and cannot be empty.")
    if len(cleaned) > max_len:
        raise ValueError(f"{field_name} must not exceed {max_len} characters (received {len(cleaned)}).")
    return cleaned


def assign_price_season(month: int) -> str:
    """Assign agricultural price season from calendar month (1-12)."""
    if month in [6, 7, 8, 9, 10]:
        return "Kharif"
    elif month in [11, 12, 1, 2, 3]:
        return "Rabi"
    else:
        return "Zaid"


# ==============================================================================
# 2B. CACHED METADATA & HISTORICAL BASELINE PROVIDERS (READ-ONLY)
# ==============================================================================

@cache_resource
def get_yield_ui_metadata() -> Dict[str, Any]:
    """Provide verified dropdown options for the Crop Yield UI from training encoders."""
    encoders = load_yield_encoders()
    area_df = load_yield_area_baseline()

    states = sorted(encoders['State']['categories'])
    seasons = sorted(encoders['Season']['categories'])
    crops = ["Rice", "Wheat", "Maize", "Cotton(lint)", "Soyabean", "Arhar/Tur", "Potato", "Onion", "Tomato"]

    state_to_districts: Dict[str, list[str]] = {}
    for st_name, grp in area_df.groupby('State'):
        # Display clean title case for readability while encoder uses case-insensitive matching
        dists = sorted({str(d).strip().title() for d in grp['District'].dropna().unique()})
        state_to_districts[str(st_name)] = dists

    return {
        "crops": crops,
        "states": states,
        "seasons": seasons,
        "state_to_districts": state_to_districts,
    }


@cache_resource
def get_price_ui_metadata() -> Dict[str, Any]:
    """Provide verified dropdown options and real monthly baselines from training data."""
    encoders = load_price_encoders()
    price_train_path = os.path.join(FEATURES_DIR, "crop_price_train.parquet")
    if not os.path.exists(price_train_path):
        raise FileNotFoundError(f"Training price feature file not found: {price_train_path}")

    df_p = pd.read_parquet(
        price_train_path,
        columns=['State', 'District', 'Market', 'Commodity', 'Variety', 'Grade', 'Month', 'Modal_Price'],
    )

    # Geographic hierarchy
    geo = df_p[['State', 'District', 'Market']].drop_duplicates()
    states = sorted(geo['State'].dropna().unique().tolist())

    state_to_districts: Dict[str, list[str]] = {}
    for st_name, grp in geo.groupby('State'):
        state_to_districts[str(st_name)] = sorted(grp['District'].dropna().unique().tolist())

    district_to_markets: Dict[Tuple[str, str], list[str]] = {}
    for (st_name, dist_name), grp in geo.groupby(['State', 'District']):
        district_to_markets[(str(st_name), str(dist_name))] = sorted(grp['Market'].dropna().unique().tolist())

    # Commodity -> Varieties
    comm_var = df_p[['Commodity', 'Variety']].drop_duplicates()
    commodity_to_varieties: Dict[str, list[str]] = {}
    for comm_name, grp in comm_var.groupby('Commodity'):
        vars_list = sorted(grp['Variety'].dropna().unique().tolist())
        commodity_to_varieties[str(comm_name)] = vars_list

    # Real monthly baseline quantiles (25th, Median, 75th) per Commodity
    monthly_stats = (
        df_p.groupby(['Commodity', 'Month'])['Modal_Price']
        .agg(
            Min_Price=lambda s: float(np.percentile(s, 25)),
            Modal_Price='median',
            Max_Price=lambda s: float(np.percentile(s, 75)),
            Observations='count',
        )
        .reset_index()
    )

    grades = sorted(encoders['Grade']['categories'])
    display_crops = ["Rice", "Wheat", "Maize", "Cotton", "Soyabean", "Arhar/Tur", "Potato", "Onion", "Tomato"]

    return {
        "crops": display_crops,
        "states": states,
        "state_to_districts": state_to_districts,
        "district_to_markets": district_to_markets,
        "commodity_to_varieties": commodity_to_varieties,
        "grades": grades,
        "monthly_baseline": monthly_stats,
    }


# ==============================================================================
# 3. CROP YIELD INFERENCE INTERFACE
# ==============================================================================

def predict_crop_yield(
    crop: str,
    state: str,
    district: str,
    season: str,
    user_farm_area_ha: float,
    crop_year: int = 2024,
    district_macro_area_ha: Optional[float] = None,
    allow_fallback: bool = True
) -> Dict[str, Any]:
    """
    Predict crop productivity (MT/ha) and gross farm production (MT) using the
    selected XGBoost regression model.

    Important Agronomic & Methodological Separation:
      - user_farm_area_ha: Farmer's individual landholding (e.g. 2.5 ha). Used
        STRICTLY to calculate gross farm harvest: Total_MT = Yield_MT_ha * user_farm_area_ha.
      - district_macro_area_ha: Macro-scale aggregate district cultivation acreage.
        If omitted, the engine queries the training baseline table to retrieve the
        historical district median acreage for (State, District, Crop, Season).
        Never substitutes smallholder farm size as district-scale acreage.

    Parameters:
      crop: Crop name (one of 9 approved crops).
      state: State name.
      district: District name.
      season: Cropping season (Kharif, Rabi, Zaid, Whole Year, etc.).
      user_farm_area_ha: Individual farm area in hectares (must be > 0).
      crop_year: Target agricultural year (default: 2024).
      district_macro_area_ha: Optional known district aggregate acreage.
      allow_fallback: Whether to use national median acreage if district is new.

    Returns:
      Dictionary containing predicted yield, total production, confidence bands,
      feature vector, and area mapping audit information.
    """
    # 1. Input Validation
    if user_farm_area_ha is None or float(user_farm_area_ha) <= 0:
        raise ValueError(f"Invalid farm area: {user_farm_area_ha} ha. Cultivated area must be greater than zero.")
    crop = _validate_text_field(crop, "Crop name", required=True)
    state = _validate_text_field(state, "State name", required=True)
    district = _validate_text_field(district, "District name", required=True)
    season = _validate_text_field(season, "Cropping season", required=True)
    if crop_year < 1997 or crop_year > 2050:
        raise ValueError(f"Invalid crop year '{crop_year}'. Supported range is 1997 to 2050.")

    clean_crop = _lookup_crop_name(crop)
    if not clean_crop or clean_crop not in APPROVED_CROPS:
        raise ValueError(
            f"Unsupported crop '{crop}'. FarmSathi Pro models are trained exclusively on "
            f"the nine approved staple crops: {APPROVED_CROPS}."
        )

    # 2. Load Models & Encoders (verify SHA-256 integrity on disk prior to use)
    validate_artifacts_exist()
    verify_model_artifact_hash("yield_model", YIELD_MODEL_PATH)
    model = load_yield_model()
    encoders = load_yield_encoders()
    area_baseline_df = load_yield_area_baseline()

    # 3. Resolve District Macro Acreage (Leakage-Free Historical Baseline Mapping)
    area_mapping_source = "USER_SPECIFIED_DISTRICT_ACREAGE"
    resolved_district_area = district_macro_area_ha

    if resolved_district_area is None or resolved_district_area <= 0:
        # Query training baseline table for (State, District, Crop, Season)
        match_mask = (
            (area_baseline_df['State'].str.lower() == state.strip().lower()) &
            (area_baseline_df['District'].str.lower() == district.strip().lower()) &
            (area_baseline_df['Crop'].str.lower() == clean_crop.lower()) &
            (area_baseline_df['Season'].str.lower() == season.strip().lower())
        )
        matched_rows = area_baseline_df[match_mask]

        if not matched_rows.empty:
            resolved_district_area = float(matched_rows['District_Median_Area_Ha'].iloc[0])
            area_mapping_source = "DISTRICT_HISTORICAL_TRAINING_MEDIAN"
        else:
            # Fallback 1: Match by District and Crop across all seasons
            dist_crop_mask = (
                (area_baseline_df['District'].str.lower() == district.strip().lower()) &
                (area_baseline_df['Crop'].str.lower() == clean_crop.lower())
            )
            matched_dist = area_baseline_df[dist_crop_mask]
            if not matched_dist.empty:
                resolved_district_area = float(matched_dist['District_Median_Area_Ha'].median())
                area_mapping_source = "DISTRICT_CROP_HISTORICAL_MEDIAN"
            elif allow_fallback:
                # Fallback 2: National crop-season median district acreage
                crop_season_mask = (area_baseline_df['Crop'].str.lower() == clean_crop.lower())
                matched_crop = area_baseline_df[crop_season_mask]
                resolved_district_area = float(matched_crop['District_Median_Area_Ha'].median()) if not matched_crop.empty else 1000.0
                area_mapping_source = "NATIONAL_CROP_MEDIAN_DISTRICT_ACREAGE_FALLBACK"
            else:
                raise ValueError(f"No historical acreage data found for {district}, {clean_crop}, {season}.")

    # 4. Feature Encoding
    crop_group = CROP_GROUP_MAP.get(clean_crop, "Cereals")
    is_veg = 1 if crop_group == "Vegetables" else 0

    state_code = _lookup_code(encoders['State']['mapping'], state, encoders['State']['unknown_code'])
    district_code = _lookup_code(encoders['District']['mapping'], district, encoders['District']['unknown_code'])
    season_code = _lookup_code(encoders['Season']['mapping'], season, encoders['Season']['unknown_code'])
    crop_code = _lookup_code(encoders['Crop']['mapping'], clean_crop, encoders['Crop']['unknown_code'])
    crop_group_code = _lookup_code(encoders['Crop_Group']['mapping'], crop_group, encoders['Crop_Group']['unknown_code'])

    trend_index = int(crop_year - 1997)
    area_log = float(np.log1p(resolved_district_area))

    feature_dict = {
        'State_Code': int(state_code),
        'District_Code': int(district_code),
        'Season_Code': int(season_code),
        'Crop_Code': int(crop_code),
        'Crop_Group_Code': int(crop_group_code),
        'Is_Vegetable_Group': int(is_veg),
        'Crop_Year': int(crop_year),
        'Trend_Index': int(trend_index),
        'Area_Hectares_Log': float(area_log)
    }

    # Assemble exact feature dataframe
    X_input = pd.DataFrame([feature_dict])[YIELD_FEATURE_COLS]

    # 5. Predict & Enforce Physical Bounds
    raw_pred = float(model.predict(X_input)[0])
    predicted_yield_mt_ha = float(max(0.0, raw_pred))
    total_production_mt = float(round(predicted_yield_mt_ha * user_farm_area_ha, 2))

    # Biological sanity checks & confidence interval (based on Test RMSE = 2.747 MT/ha)
    test_rmse = 2.7472
    lower_yield_bound = float(max(0.0, predicted_yield_mt_ha - test_rmse))
    upper_yield_bound = float(predicted_yield_mt_ha + test_rmse)

    return {
        "status": "SUCCESS",
        "model_used": "XGBoost Regressor (hist binning, depth=8)",
        "target_crop": clean_crop,
        "location": f"{district}, {state}",
        "season": season,
        "crop_year": crop_year,
        "predicted_yield_mt_ha": round(predicted_yield_mt_ha, 4),
        "user_farm_area_ha": user_farm_area_ha,
        "total_farm_production_mt": total_production_mt,
        "confidence_band": {
            "lower_yield_mt_ha": round(lower_yield_bound, 4),
            "upper_yield_mt_ha": round(upper_yield_bound, 4),
            "metric_rmse": test_rmse
        },
        "area_mapping": {
            "district_acreage_used_ha": round(resolved_district_area, 2),
            "mapping_source": area_mapping_source,
            "explanation": (
                "District macro-acreage was used to infer regional technology & concentration "
                "scale. User farm area was applied strictly to calculate farm gross harvest."
            )
        },
        "encoding_audit": {
            "is_known_state": state_code != -1,
            "is_known_district": district_code != -1,
            "is_known_season": season_code != -1
        },
        "feature_vector": feature_dict
    }


# ==============================================================================
# 4. CROP PRICE INFERENCE INTERFACE
# ==============================================================================

def predict_crop_price(
    commodity: str,
    state: str,
    district: str,
    market: str,
    variety: str = "Other",
    grade: str = "FAQ",
    arrival_date: Optional[Union[str, datetime.date]] = None,
    recent_modal_price: Optional[float] = None,
    season: Optional[str] = None,
    days_since_last_arrival: Optional[float] = None,
    rolling_7d_price: Optional[float] = None,
    rolling_14d_price: Optional[float] = None,
    rolling_30d_price: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Predict wholesale mandi modal price (Rs./Quintal) using the selected LightGBM
    regression model.

    Handling of Missing Lags & APMC Normalization:
      - Normalizes market name (strips trailing 'APMC') to unlock 94.58% known codes.
      - Passes only historically available lag/rolling inputs without fabrication.
      - If recent_modal_price is omitted/None, LightGBM natively routes missing
        features (np.nan) AND queries the 8,732-entry District-Season-Commodity
        training fallback table.
    """
    # 1. Input Validation
    commodity = _validate_text_field(commodity, "Commodity name", required=True)
    state = _validate_text_field(state, "State name", required=True)
    district = _validate_text_field(district, "District name", required=True)
    market = _validate_text_field(market, "Regulated Mandi (APMC) name", required=True)
    variety = _validate_text_field(variety if variety is not None else "Other", "Variety", required=False) or "Other"
    grade = _validate_text_field(grade if grade is not None else "FAQ", "Grade", required=False) or "FAQ"
    if season is not None:
        season = _validate_text_field(season, "Season", required=False) or None
    if recent_modal_price is not None and float(recent_modal_price) < 0:
        raise ValueError(f"Invalid benchmark modal price: {recent_modal_price}. Price cannot be negative.")

    clean_commodity = _lookup_commodity_name(commodity)
    if not clean_commodity:
        raise ValueError(
            f"Unsupported commodity '{commodity}'. FarmSathi Pro models support: "
            f"{sorted(list(set(COMMODITY_NAME_MAPPING.values())))}."
        )

    # 2. Date Processing & Cyclical Calendar Engineering
    if arrival_date is None:
        target_date = datetime.date.today()
    elif isinstance(arrival_date, str):
        try:
            target_date = datetime.date.fromisoformat(arrival_date.strip())
        except ValueError as exc:
            raise ValueError(f"Invalid arrival date '{arrival_date}'. Expected ISO format YYYY-MM-DD.") from exc
    elif isinstance(arrival_date, datetime.datetime):
        target_date = arrival_date.date()
    elif isinstance(arrival_date, datetime.date):
        target_date = arrival_date
    else:
        raise ValueError(f"Unsupported arrival_date type: {type(arrival_date).__name__}")

    year = target_date.year
    month = target_date.month
    day = target_date.day
    day_of_week = target_date.weekday()
    day_of_year = target_date.timetuple().tm_yday

    month_sin = float(np.sin(2 * np.pi * month / 12.0))
    month_cos = float(np.cos(2 * np.pi * month / 12.0))
    dayofyear_sin = float(np.sin(2 * np.pi * day_of_year / 365.25))
    dayofyear_cos = float(np.cos(2 * np.pi * day_of_year / 365.25))

    # Auto-assign Season if missing
    resolved_season = season.strip() if (isinstance(season, str) and season.strip()) else assign_price_season(month)

    # 3. Load Models & Encoders (verify SHA-256 integrity on disk prior to use)
    validate_artifacts_exist()
    verify_model_artifact_hash("price_model", PRICE_MODEL_PATH)
    model = load_price_model()
    encoders = load_price_encoders()
    fallback_df = load_price_fallback_table()

    # 4. APMC Market Normalization & Case-Safe Categorical Lookup
    norm_market = normalize_apmc_name(market)
    market_code = _lookup_code(encoders['Market_Normalized']['mapping'], norm_market, -1)
    if market_code == -1:
        market_code = _lookup_code(encoders['Market']['mapping'], market, -1)

    state_code = _lookup_code(encoders['State']['mapping'], state, encoders['State']['unknown_code'])
    district_code = _lookup_code(encoders['District']['mapping'], district, encoders['District']['unknown_code'])
    comm_code = _lookup_code(encoders['Commodity']['mapping'], clean_commodity, encoders['Commodity']['unknown_code'])
    variety_code = _lookup_code(encoders['Variety']['mapping'], variety or "Other", encoders['Variety']['unknown_code'])
    grade_code = _lookup_code(encoders['Grade']['mapping'], grade or "FAQ", encoders['Grade']['unknown_code'])
    season_code = _lookup_code(encoders['Season']['mapping'], resolved_season, encoders['Season']['unknown_code'])

    # 5. Handle Historical Lag & Rolling Price Signals (Strictly Provided Values Only, Zero Fabrication)
    fallback_used = False
    fallback_price_value = None
    fallback_observations = 0
    lag_source = "COLD_START_NATIVE_MISSING"

    lag_1 = np.nan
    days_since = np.nan
    roll_7 = float(rolling_7d_price) if (rolling_7d_price is not None and rolling_7d_price > 0) else np.nan
    roll_14 = float(rolling_14d_price) if (rolling_14d_price is not None and rolling_14d_price > 0) else np.nan
    roll_30 = float(rolling_30d_price) if (rolling_30d_price is not None and rolling_30d_price > 0) else np.nan
    has_roll_14 = not pd.isna(roll_14)

    if recent_modal_price is not None and float(recent_modal_price) > 0:
        lag_1 = float(recent_modal_price)
        has_lag_1 = True
        if days_since_last_arrival is not None and float(days_since_last_arrival) >= 1:
            days_since = float(days_since_last_arrival)
        ratio_30 = float(lag_1 / roll_30) if (not pd.isna(roll_30) and roll_30 > 0) else np.nan
        lag_source = "USER_RECENT_LAG1_QUOTE"
    else:
        has_lag_1 = False
        ratio_30 = np.nan
        # Query Training-Only District-Season-Commodity Fallback Table
        fb_mask = (
            (fallback_df['District'].str.lower() == district.strip().lower()) &
            (fallback_df['Season'].str.lower() == resolved_season.lower()) &
            (fallback_df['Commodity'].str.lower() == clean_commodity.lower())
        )
        matched_fb = fallback_df[fb_mask]
        if not matched_fb.empty:
            fallback_price_value = float(matched_fb['Fallback_Median_Price'].iloc[0])
            fallback_observations = int(matched_fb['Training_Observations'].iloc[0])
            fallback_used = True
            lag_source = "DISTRICT_SEASON_HISTORICAL_FALLBACK"

    # Assemble Feature Dictionary (Strict 24 columns in training order)
    feature_dict = {
        'State_Code': int(state_code),
        'District_Code': int(district_code),
        'Market_Code': int(market_code),
        'Commodity_Code': int(comm_code),
        'Variety_Code': int(variety_code),
        'Grade_Code': int(grade_code),
        'Season_Code': int(season_code),
        'Year': int(year),
        'Month': int(month),
        'Day': int(day),
        'DayOfWeek': int(day_of_week),
        'DayOfYear': int(day_of_year),
        'Month_Sin': float(month_sin),
        'Month_Cos': float(month_cos),
        'DayOfYear_Sin': float(dayofyear_sin),
        'DayOfYear_Cos': float(dayofyear_cos),
        'Lag_1_Price': lag_1,
        'Days_Since_Last_Arrival': days_since,
        'Rolling_7D_Price': roll_7,
        'Rolling_14D_Price': roll_14,
        'Rolling_30D_Price': roll_30,
        'Price_Ratio_30D': ratio_30,
        'Has_Lag_1': bool(has_lag_1),
        'Has_Rolling_14D': bool(has_roll_14)
    }

    X_input = pd.DataFrame([feature_dict])[PRICE_FEATURE_COLS]

    # 6. Predict & Enforce Non-Negative Physical Bounds
    raw_pred = float(model.predict(X_input)[0])
    predicted_modal_price = float(max(0.0, raw_pred))

    # Calculate expected trading band (±10% market spread around modal price)
    min_expected_price = float(round(predicted_modal_price * 0.90))
    max_expected_price = float(round(predicted_modal_price * 1.10))

    return {
        "status": "SUCCESS",
        "model_used": "LightGBM Regressor (native NaN handling, lr=0.08)",
        "commodity": clean_commodity,
        "market": market,
        "market_normalized": norm_market,
        "is_known_market": market_code != -1,
        "location": f"{district}, {state}",
        "season": resolved_season,
        "arrival_date": target_date.isoformat(),
        "predicted_modal_price_rs_qtl": round(predicted_modal_price, 2),
        "expected_price_band": {
            "min_price_rs_qtl": min_expected_price,
            "modal_price_rs_qtl": round(predicted_modal_price, 2),
            "max_price_rs_qtl": max_expected_price
        },
        "lag_feature_handling": {
            "lag_source": lag_source,
            "has_lag_1": has_lag_1,
            "fallback_available": fallback_used,
            "fallback_median_price_rs_qtl": fallback_price_value,
            "fallback_training_observations": fallback_observations
        },
        "encoding_audit": {
            "is_known_state": state_code != -1,
            "is_known_district": district_code != -1,
            "is_known_market": market_code != -1,
            "is_known_variety": variety_code != -1,
            "is_known_grade": grade_code != -1,
        },
        "feature_vector": {
            k: (None if pd.isna(v) else v) for k, v in feature_dict.items()
        }
    }
