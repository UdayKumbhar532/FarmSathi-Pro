"""
FarmSathi Pro – Dashboard Aggregation Service
==============================================
Provides cached, read-only aggregations from:
  1. SQLite User Prediction History (services/history_service.py) — never conflated
     with training/dataset row counts; automatically refreshes when new rows arrive.
  2. Processed Crop Yield Dataset (datasets/processed/crop_yield_cleaned.parquet).
  3. Processed Mandi Price Dataset (datasets/processed/mandi_prices_selected_crops.parquet).
  4. Phase 3 Model Evaluation JSONs (ml_training/results/*_model_metrics.json).
  5. Project Feature Pipeline Configuration (ml_training/features/*.json).
"""
from __future__ import annotations

import os
import json
import functools
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from services.history_service import (
    get_history_db_revision,
    get_prediction_counts,
    get_recent_predictions,
)
from services.prediction_engine import APPROVED_CROPS, COMMODITY_NAME_MAPPING

try:
    import streamlit as st
    cache_data = st.cache_data
except Exception:
    def cache_data(*d_args, **d_kwargs):
        def decorator(func):
            return functools.lru_cache(maxsize=16)(func)
        if d_args and callable(d_args[0]):
            return decorator(d_args[0])
        return decorator

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_YIELD_PARQUET = os.path.join(BASE_DIR, "datasets", "processed", "crop_yield_cleaned.parquet")
DEFAULT_PRICE_PARQUET = os.path.join(BASE_DIR, "datasets", "processed", "mandi_prices_selected_crops.parquet")
DEFAULT_YIELD_METRICS_JSON = os.path.join(BASE_DIR, "ml_training", "results", "crop_yield_model_metrics.json")
DEFAULT_PRICE_METRICS_JSON = os.path.join(BASE_DIR, "ml_training", "results", "crop_price_model_metrics.json")
DEFAULT_YIELD_PIPELINE_JSON = os.path.join(BASE_DIR, "ml_training", "features", "crop_yield_feature_pipeline.json")
DEFAULT_PRICE_PIPELINE_JSON = os.path.join(BASE_DIR, "ml_training", "features", "crop_price_feature_pipeline.json")


class DashboardDataError(RuntimeError):
    """Raised when a required processed dataset, config, or evaluation artifact is missing or corrupted."""


# ==============================================================================
# 1. HISTORY-BACKED DASHBOARD COUNTS & RECENT ACTIVITY (AUTO-REFRESH ON WRITE)
# ==============================================================================

@cache_data
def _cached_history_counts(db_path: Optional[str], revision: Tuple[int, int]) -> Dict[str, int]:
    """Cached by SQLite revision (row_count, max_id) so writes refresh immediately."""
    _ = revision
    return get_prediction_counts(db_path=db_path)


@cache_data
def _cached_recent_activities(limit: int, db_path: Optional[str], revision: Tuple[int, int]) -> pd.DataFrame:
    """Cached by SQLite revision (row_count, max_id) so writes refresh immediately."""
    _ = revision
    return get_recent_predictions(limit=limit, db_path=db_path)


def invalidate_dashboard_cache() -> None:
    """Explicitly clear cached dashboard history functions when called inside Streamlit."""
    for fn in (_cached_history_counts, _cached_recent_activities):
        if hasattr(fn, "clear"):
            try:
                fn.clear()
            except Exception:
                pass


def get_total_yield_predictions(db_path: Optional[str] = None) -> int:
    """Return total user-generated Crop Yield predictions from SQLite history."""
    rev = get_history_db_revision(db_path)
    return int(_cached_history_counts(db_path, rev)["yield"])


def get_total_price_predictions(db_path: Optional[str] = None) -> int:
    """Return total user-generated Crop Price predictions from SQLite history."""
    rev = get_history_db_revision(db_path)
    return int(_cached_history_counts(db_path, rev)["price"])


def get_prediction_activity_summary(db_path: Optional[str] = None) -> Dict[str, int]:
    """Return total, yield, and price user-prediction counts from SQLite history."""
    rev = get_history_db_revision(db_path)
    return dict(_cached_history_counts(db_path, rev))


def get_recent_prediction_activities(limit: int = 5, db_path: Optional[str] = None) -> pd.DataFrame:
    """Return the most recent user-generated prediction activities from SQLite history."""
    rev = get_history_db_revision(db_path)
    return _cached_recent_activities(limit, db_path, rev).copy()


# ==============================================================================
# 2. SUPPORTED CROPS CONFIGURATION
# ==============================================================================

@cache_data
def get_supported_crops(
    yield_pipeline_path: Optional[str] = None,
    price_pipeline_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Load supported crop counts and canonical crop list from actual project config."""
    yp = os.path.abspath(yield_pipeline_path) if yield_pipeline_path else DEFAULT_YIELD_PIPELINE_JSON
    pp = os.path.abspath(price_pipeline_path) if price_pipeline_path else DEFAULT_PRICE_PIPELINE_JSON

    for label, path in [("Yield pipeline config", yp), ("Price pipeline config", pp)]:
        if not os.path.exists(path):
            raise DashboardDataError(f"{label} not found at '{path}'.")

    try:
        with open(yp, "r", encoding="utf-8") as f:
            y_cfg = json.load(f)
        with open(pp, "r", encoding="utf-8") as f:
            p_cfg = json.load(f)
    except Exception as exc:
        raise DashboardDataError(f"Failed to parse pipeline configuration JSON: {exc}") from exc

    yield_crops_count = int(y_cfg.get("categorical_mappings", {}).get("Crop", {}).get("num_categories", len(APPROVED_CROPS)))
    price_comm_count = int(p_cfg.get("categorical_encoders", {}).get("Commodity", {}).get("categories_count", 9))

    return {
        "approved_crops": list(APPROVED_CROPS),
        "yield_crops_count": yield_crops_count,
        "price_commodities_count": price_comm_count,
        "commodity_mapping": dict(COMMODITY_NAME_MAPPING),
    }


# ==============================================================================
# 3. PROCESSED CROP YIELD DATASET STATISTICS
# ==============================================================================

@cache_data
def get_crop_yield_statistics(yield_parquet_path: Optional[str] = None) -> Dict[str, Any]:
    """Compute genuine crop yield and production statistics from crop_yield_cleaned.parquet."""
    path = os.path.abspath(yield_parquet_path) if yield_parquet_path else DEFAULT_YIELD_PARQUET
    if not os.path.exists(path):
        raise DashboardDataError(f"Processed crop yield dataset not found at '{path}'.")

    required_cols = [
        "State",
        "District",
        "Crop_Year",
        "Season",
        "Crop",
        "Area_Hectares",
        "Production_MT",
        "Crop_Yield_MT_per_Hectare",
    ]
    try:
        df = pd.read_parquet(path, columns=required_cols)
    except Exception as exc:
        raise DashboardDataError(f"Failed to read crop yield parquet '{path}': {exc}") from exc

    if df.empty:
        raise DashboardDataError(f"Processed crop yield dataset '{path}' is empty.")

    df_pos = df[df["Crop_Yield_MT_per_Hectare"] > 0].copy()
    if df_pos.empty:
        raise DashboardDataError(f"No positive-yield records found in '{path}'.")

    latest_year = int(df_pos["Crop_Year"].max())
    df_latest = df_pos[df_pos["Crop_Year"] == latest_year]

    # Production by crop (all years + latest complete year)
    prod_all = (
        df_pos.groupby("Crop", as_index=False)
        .agg(
            Total_Production_MT=("Production_MT", "sum"),
            Total_Area_Ha=("Area_Hectares", "sum"),
            Records=("Crop_Yield_MT_per_Hectare", "count"),
        )
    )
    prod_latest = (
        df_latest.groupby("Crop", as_index=False)["Production_MT"]
        .sum()
        .rename(columns={"Production_MT": "Latest_Year_Production_MT"})
    )
    production_by_crop = (
        prod_all.merge(prod_latest, on="Crop", how="left")
        .fillna({"Latest_Year_Production_MT": 0.0})
        .sort_values("Latest_Year_Production_MT", ascending=False)
        .reset_index(drop=True)
    )

    # Yield by crop (mean, median, weighted)
    yield_by_crop = (
        df_pos.groupby("Crop", as_index=False)
        .agg(
            Mean_Yield_MT_Ha=("Crop_Yield_MT_per_Hectare", "mean"),
            Median_Yield_MT_Ha=("Crop_Yield_MT_per_Hectare", "median"),
            Total_Production_MT=("Production_MT", "sum"),
            Total_Area_Ha=("Area_Hectares", "sum"),
            Records=("Crop_Yield_MT_per_Hectare", "count"),
        )
    )
    yield_by_crop["Weighted_Yield_MT_Ha"] = np.where(
        yield_by_crop["Total_Area_Ha"] > 0,
        yield_by_crop["Total_Production_MT"] / yield_by_crop["Total_Area_Ha"],
        0.0,
    )
    yield_by_crop = yield_by_crop.sort_values("Mean_Yield_MT_Ha", ascending=False).reset_index(drop=True)

    # Real seasonal crop summary
    seasonal_rows: List[Dict[str, Any]] = []
    for season_name, grp in df_pos.groupby("Season"):
        top_crops = grp["Crop"].value_counts().head(5).index.tolist()
        seasonal_rows.append({
            "Season": str(season_name),
            "Records": int(len(grp)),
            "Top_Crops": top_crops,
        })
    seasonal_df = pd.DataFrame(seasonal_rows).sort_values("Records", ascending=False).reset_index(drop=True)

    return {
        "total_records": int(len(df)),
        "positive_records": int(len(df_pos)),
        "zero_records": int((df["Crop_Yield_MT_per_Hectare"] == 0).sum()),
        "year_min": int(df_pos["Crop_Year"].min()),
        "year_max": latest_year,
        "latest_year": latest_year,
        "latest_year_records": int(len(df_latest)),
        "states_count": int(df_pos["State"].nunique()),
        "districts_count": int(df_pos["District"].nunique()),
        "crops_count": int(df_pos["Crop"].nunique()),
        "overall_mean_yield_mt_ha": round(float(df_pos["Crop_Yield_MT_per_Hectare"].mean()), 2),
        "overall_median_yield_mt_ha": round(float(df_pos["Crop_Yield_MT_per_Hectare"].median()), 2),
        "production_by_crop": production_by_crop,
        "yield_by_crop": yield_by_crop,
        "seasonal_summary": seasonal_df,
    }


# ==============================================================================
# 4. PROCESSED MANDI PRICE SUMMARIES
# ==============================================================================

@cache_data
def get_mandi_price_summaries(price_parquet_path: Optional[str] = None) -> Dict[str, Any]:
    """Compute genuine mandi wholesale price summaries from mandi_prices_selected_crops.parquet."""
    path = os.path.abspath(price_parquet_path) if price_parquet_path else DEFAULT_PRICE_PARQUET
    if not os.path.exists(path):
        raise DashboardDataError(f"Processed mandi price dataset not found at '{path}'.")

    required_cols = ["State", "District", "Market", "Commodity", "Arrival_Date", "Modal_Price"]
    try:
        df = pd.read_parquet(path, columns=required_cols)
    except Exception as exc:
        raise DashboardDataError(f"Failed to read mandi price parquet '{path}': {exc}") from exc

    if df.empty:
        raise DashboardDataError(f"Processed mandi price dataset '{path}' is empty.")

    dates = pd.to_datetime(df["Arrival_Date"], errors="coerce")
    if dates.isna().all():
        raise DashboardDataError(f"Invalid Arrival_Date values in '{path}'.")

    df = df.assign(_dt=dates, _year=dates.dt.year, _month=dates.dt.month).dropna(subset=["_dt", "Modal_Price"])
    latest_year = int(df["_year"].max())
    df_latest = df[df["_year"] == latest_year]

    monthly_price_trends = (
        df.groupby(["Commodity", "_month"], as_index=False)["Modal_Price"]
        .agg(
            Min_Price=lambda s: float(np.percentile(s, 25)),
            Modal_Price="median",
            Max_Price=lambda s: float(np.percentile(s, 75)),
            Observations="count",
        )
        .rename(columns={"_month": "Month"})
        .sort_values(["Commodity", "Month"])
        .reset_index(drop=True)
    )

    commodity_summary = (
        df.groupby("Commodity", as_index=False)
        .agg(
            Records=("Modal_Price", "count"),
            Mean_Modal_Price=("Modal_Price", "mean"),
            Median_Modal_Price=("Modal_Price", "median"),
        )
        .sort_values("Records", ascending=False)
        .reset_index(drop=True)
    )

    return {
        "total_records": int(len(df)),
        "states_count": int(df["State"].nunique()),
        "districts_count": int(df["District"].nunique()),
        "markets_count": int(df["Market"].nunique()),
        "commodities_count": int(df["Commodity"].nunique()),
        "date_min": df["_dt"].min().date().isoformat(),
        "date_max": df["_dt"].max().date().isoformat(),
        "overall_mean_modal_price": round(float(df["Modal_Price"].mean()), 2),
        "overall_median_modal_price": round(float(df["Modal_Price"].median()), 2),
        "latest_year": latest_year,
        "latest_year_records": int(len(df_latest)),
        "latest_year_mean_modal_price": round(float(df_latest["Modal_Price"].mean()), 2),
        "latest_year_median_modal_price": round(float(df_latest["Modal_Price"].median()), 2),
        "monthly_price_trends": monthly_price_trends,
        "commodity_summary": commodity_summary,
    }


# ==============================================================================
# 5. ACTUAL MODEL EVALUATION METRICS
# ==============================================================================

@cache_data
def get_model_evaluation_metrics(
    yield_metrics_path: Optional[str] = None,
    price_metrics_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Load actual Phase 3 evaluation metrics for Yield and Price pipelines."""
    yp = os.path.abspath(yield_metrics_path) if yield_metrics_path else DEFAULT_YIELD_METRICS_JSON
    pp = os.path.abspath(price_metrics_path) if price_metrics_path else DEFAULT_PRICE_METRICS_JSON

    for label, path in [("Yield evaluation metrics", yp), ("Price evaluation metrics", pp)]:
        if not os.path.exists(path):
            raise DashboardDataError(f"{label} file not found at '{path}'.")

    try:
        with open(yp, "r", encoding="utf-8") as f:
            y_json = json.load(f)
        with open(pp, "r", encoding="utf-8") as f:
            p_json = json.load(f)
    except Exception as exc:
        raise DashboardDataError(f"Failed to parse model evaluation JSON: {exc}") from exc

    y_models = y_json.get("models")
    p_models = p_json.get("models")
    if not isinstance(y_models, dict) or not isinstance(p_models, dict):
        raise DashboardDataError("Evaluation JSON structure missing required 'models' dictionary.")

    yield_rows: List[Dict[str, Any]] = []
    for name, info in y_models.items():
        if info.get("status") != "SUCCESS":
            continue
        tm = info.get("test_metrics", {})
        vm = info.get("validation_metrics", {})
        yield_rows.append({
            "Model": name,
            "Val_MAE": vm.get("mae"),
            "Val_RMSE": vm.get("rmse"),
            "Val_R2": vm.get("r2"),
            "Test_MAE": tm.get("mae"),
            "Test_RMSE": tm.get("rmse"),
            "Test_R2": tm.get("r2"),
            "Train_Time_S": info.get("training_time_seconds"),
        })

    price_rows: List[Dict[str, Any]] = []
    for name, info in p_models.items():
        if info.get("status") != "SUCCESS":
            continue
        tm_overall = info.get("test_metrics", {}).get("overall", {})
        vm = info.get("validation_metrics", {})
        price_rows.append({
            "Model": name,
            "Val_MAE": vm.get("mae"),
            "Val_RMSE": vm.get("rmse"),
            "Val_R2": vm.get("r2"),
            "Test_MAE": tm_overall.get("mae"),
            "Test_RMSE": tm_overall.get("rmse"),
            "Test_R2": tm_overall.get("r2"),
            "Test_WAPE": tm_overall.get("wape"),
            "Train_Time_S": info.get("training_time_seconds"),
        })

    return {
        "yield_algorithms_count": len(yield_rows),
        "price_algorithms_count": len(price_rows),
        "total_trained_models": len(yield_rows) + len(price_rows),
        "primary_yield_model": "XGBoost Regressor",
        "primary_price_model": "LightGBM Regressor",
        "yield_metrics_df": pd.DataFrame(yield_rows),
        "price_metrics_df": pd.DataFrame(price_rows),
        "yield_raw": y_json,
        "price_raw": p_json,
    }
