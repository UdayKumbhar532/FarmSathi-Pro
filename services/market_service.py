"""
FarmSathi Pro – Market Insights Data Service
=============================================
Cached, read-only analytical engine backed exclusively by:
  datasets/processed/mandi_prices_selected_crops.parquet (9 approved commodities)

Design Guarantees:
  - Loads only necessary columns into cache once; precomputes Market_Norm and
    Season once at load time (never recalculated per filter interaction).
  - Preserves (State, District, Market_Norm) hierarchy to avoid cross-state
    market name collisions during APMC normalization.
  - Strictly distinguishes distinct market counts from price observation counts.
  - Never fabricates arrival quintals, supply volumes, or zero-filled gaps.
  - Distinguishes historical Agmarknet observations (2015, 2020, 2025, partial
    2026 ending 2026-04-20) from LightGBM model predictions.
"""
from __future__ import annotations

import os
import datetime
import functools
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from services.prediction_engine import (
    COMMODITY_NAME_MAPPING,
    assign_price_season,
    normalize_apmc_name,
)

try:
    import streamlit as st
    cache_resource = st.cache_resource
    cache_data = st.cache_data
except Exception:
    def cache_resource(func):
        return functools.lru_cache(maxsize=8)(func)

    def cache_data(*d_args, **d_kwargs):
        def decorator(func):
            return functools.lru_cache(maxsize=16)(func)
        if d_args and callable(d_args[0]):
            return decorator(d_args[0])
        return decorator

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_SELECTED_CROPS_PARQUET = os.path.join(
    BASE_DIR, "datasets", "processed", "mandi_prices_selected_crops.parquet"
)

REQUIRED_MARKET_COLUMNS = [
    "State",
    "District",
    "Market",
    "Commodity",
    "Arrival_Date",
    "Min_Price",
    "Modal_Price",
    "Max_Price",
    "Year",
]

APPROVED_DISPLAY_CROPS = [
    "Rice",
    "Wheat",
    "Maize",
    "Cotton",
    "Soyabean",
    "Arhar/Tur",
    "Potato",
    "Onion",
    "Tomato",
]

DISPLAY_FROM_CANONICAL_COMMODITY = {
    "Paddy (Dhan)(Common)": "Rice",
    "Wheat": "Wheat",
    "Maize": "Maize",
    "Cotton": "Cotton",
    "Soyabean": "Soyabean",
    "Arhar (Tur/Red Gram)(Whole)": "Arhar/Tur",
    "Potato": "Potato",
    "Onion": "Onion",
    "Tomato": "Tomato",
}


class MarketDataError(RuntimeError):
    """Raised when the processed mandi prices dataset is missing, empty, or corrupted."""


def _resolve_parquet_path(price_parquet_path: Optional[str] = None) -> str:
    return os.path.abspath(price_parquet_path) if price_parquet_path else DEFAULT_SELECTED_CROPS_PARQUET


@cache_resource
def load_market_dataset(price_parquet_path: Optional[str] = None) -> pd.DataFrame:
    """
    Load necessary columns from mandi_prices_selected_crops.parquet once and
    precompute normalized APMC market names, dates, seasons, and display labels.
    """
    path = _resolve_parquet_path(price_parquet_path)
    if not os.path.exists(path):
        raise MarketDataError(f"Processed mandi price dataset not found at '{path}'.")

    try:
        df = pd.read_parquet(path, columns=REQUIRED_MARKET_COLUMNS)
    except Exception as exc:
        raise MarketDataError(f"Failed to read mandi price dataset '{path}': {exc}") from exc

    if df.empty:
        raise MarketDataError(f"Processed mandi price dataset '{path}' is empty.")

    # Parse dates cleanly
    dt = pd.to_datetime(df["Arrival_Date"], errors="coerce")
    if dt.isna().all():
        raise MarketDataError(f"Dataset '{path}' contains no valid Arrival_Date values.")

    df = df.loc[dt.notna() & df["Modal_Price"].notna()].copy()
    dt = dt.loc[df.index]

    # Precompute derived columns once (never repeated on filter changes)
    df["_dt"] = dt
    df["_date"] = dt.dt.date
    df["_year"] = dt.dt.year.astype(np.int32)
    df["_month"] = dt.dt.month.astype(np.int8)
    df["_quarter"] = ("Q" + dt.dt.quarter.astype(str))

    month_to_season = {m: assign_price_season(m) for m in range(1, 13)}
    df["Season"] = df["_month"].map(month_to_season)

    # Normalize unique market strings in O(U) then map in O(N)
    unique_markets = df["Market"].dropna().unique()
    norm_lookup = {m: normalize_apmc_name(m) for m in unique_markets}
    df["Market_Norm"] = df["Market"].map(norm_lookup).fillna("")

    df["Crop_Display"] = df["Commodity"].map(DISPLAY_FROM_CANONICAL_COMMODITY).fillna(df["Commodity"])

    # Filter strictly to the 9 canonical approved commodities
    approved_canonical = set(DISPLAY_FROM_CANONICAL_COMMODITY.keys())
    df = df[df["Commodity"].isin(approved_canonical)].copy()

    return df


def invalidate_market_cache() -> None:
    """Clear all cached Market Insights dataset and metadata objects."""
    for fn in (load_market_dataset, get_market_filter_metadata):
        if hasattr(fn, "clear"):
            try:
                fn.clear()
            except Exception:
                pass
        elif hasattr(fn, "cache_clear"):
            try:
                fn.cache_clear()
            except Exception:
                pass


@cache_data
def get_market_filter_metadata(price_parquet_path: Optional[str] = None) -> Dict[str, Any]:
    """Return cascading geographic filter options, 9 approved crops, and actual date bounds."""
    df = load_market_dataset(price_parquet_path)

    geo = df[["State", "District", "Market_Norm"]].drop_duplicates()
    states = sorted(geo["State"].dropna().unique().tolist())

    state_to_districts: Dict[str, List[str]] = {}
    for st_name, grp in geo.groupby("State"):
        state_to_districts[str(st_name)] = sorted(grp["District"].dropna().unique().tolist())

    state_to_markets: Dict[str, List[str]] = {}
    for st_name, grp in geo.groupby("State"):
        state_to_markets[str(st_name)] = sorted(
            {m for m in grp["Market_Norm"].dropna().tolist() if m}
        )

    state_district_to_markets: Dict[Tuple[str, str], List[str]] = {}
    for (st_name, dist_name), grp in geo.groupby(["State", "District"]):
        state_district_to_markets[(str(st_name), str(dist_name))] = sorted(
            {m for m in grp["Market_Norm"].dropna().tolist() if m}
        )

    years = sorted(df["_year"].unique().astype(int).tolist())
    date_min = df["_date"].min()
    date_max = df["_date"].max()

    return {
        "commodities": list(APPROVED_DISPLAY_CROPS),
        "canonical_commodities": sorted(DISPLAY_FROM_CANONICAL_COMMODITY.keys()),
        "states": states,
        "state_to_districts": state_to_districts,
        "state_to_markets": state_to_markets,
        "state_district_to_markets": state_district_to_markets,
        "years": years,
        "date_min": date_min,
        "date_max": date_max,
        "total_records": int(len(df)),
        "partial_years": {2026: "2026-01-01 to 2026-04-20 (Partial Year)"},
    }


def _to_date(val: Optional[Union[str, datetime.date, datetime.datetime]], default: datetime.date) -> datetime.date:
    if val is None:
        return default
    if isinstance(val, datetime.datetime):
        return val.date()
    if isinstance(val, datetime.date):
        return val
    if isinstance(val, str):
        return datetime.date.fromisoformat(val.strip())
    raise ValueError(f"Unsupported date type: {type(val).__name__}")


def _resolve_commodity_name(raw_crop: str) -> str:
    if not isinstance(raw_crop, str) or not raw_crop.strip():
        raise ValueError("Commodity must be a non-empty string.")
    cleaned = raw_crop.strip()
    if cleaned in DISPLAY_FROM_CANONICAL_COMMODITY:
        return cleaned
    for k, v in COMMODITY_NAME_MAPPING.items():
        if k.lower() == cleaned.lower():
            return v
    raise ValueError(
        f"Unsupported commodity '{raw_crop}'. Approved commodities: {APPROVED_DISPLAY_CROPS}."
    )


def query_market_insights(
    state: str = "All States",
    district: str = "All Districts",
    market: str = "All Mandis",
    commodity: str = "Rice",
    start_date: Optional[Union[str, datetime.date]] = None,
    end_date: Optional[Union[str, datetime.date]] = None,
    price_parquet_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Query genuine historical mandi price insights for the selected filters.
    Retains State + District context when matching normalized Market_Norm.
    """
    df = load_market_dataset(price_parquet_path)
    canon_comm = _resolve_commodity_name(commodity)
    display_comm = DISPLAY_FROM_CANONICAL_COMMODITY.get(canon_comm, commodity)

    d_min = _to_date(start_date, df["_date"].min())
    d_max = _to_date(end_date, df["_date"].max())
    if d_min > d_max:
        raise ValueError(f"Invalid date range: start_date ({d_min}) cannot exceed end_date ({d_max}).")

    # Geographic & Date mask (used for multi-crop comparison within active region/period)
    geo_date_mask = (df["_date"] >= d_min) & (df["_date"] <= d_max)
    if state and state != "All States":
        geo_date_mask &= df["State"] == state.strip()
    if district and district != "All Districts":
        geo_date_mask &= df["District"] == district.strip()
    if market and market != "All Mandis":
        norm_mkt = normalize_apmc_name(market)
        geo_date_mask &= df["Market_Norm"] == norm_mkt

    df_geo_period = df.loc[geo_date_mask]
    df_filtered = df_geo_period.loc[df_geo_period["Commodity"] == canon_comm]

    if df_filtered.empty:
        return {
            "has_data": False,
            "commodity_display": display_comm,
            "commodity_canonical": canon_comm,
            "filters": {
                "state": state,
                "district": district,
                "market": market,
                "start_date": d_min,
                "end_date": d_max,
            },
            "kpis": {
                "avg_modal_price": None,
                "median_modal_price": None,
                "min_modal_price": None,
                "max_modal_price": None,
                "distinct_markets": 0,
                "record_count": 0,
                "distinct_states": 0,
                "distinct_districts": 0,
                "actual_date_min": None,
                "actual_date_max": None,
                "includes_partial_2026": False,
            },
            "price_trends_df": pd.DataFrame(),
            "crop_comparison_df": pd.DataFrame(),
            "state_summary_df": pd.DataFrame(),
            "market_ranking_df": pd.DataFrame(),
            "reporting_frequency_df": pd.DataFrame(),
            "seasonal_df": pd.DataFrame(),
            "quarterly_df": pd.DataFrame(),
        }

    # 1. KPIs (strictly Modal_Price stats + distinct (State, District, Market_Norm) count)
    distinct_markets = int(df_filtered.groupby(["State", "District", "Market_Norm"]).ngroups)
    distinct_states = int(df_filtered["State"].nunique())
    distinct_districts = int(df_filtered["District"].nunique())
    record_count = int(len(df_filtered))
    actual_min_d = df_filtered["_date"].min()
    actual_max_d = df_filtered["_date"].max()
    includes_2026 = bool((df_filtered["_year"] == 2026).any())

    kpis = {
        "avg_modal_price": round(float(df_filtered["Modal_Price"].mean()), 2),
        "median_modal_price": round(float(df_filtered["Modal_Price"].median()), 2),
        "min_modal_price": round(float(df_filtered["Modal_Price"].min()), 2),
        "max_modal_price": round(float(df_filtered["Modal_Price"].max()), 2),
        "distinct_markets": distinct_markets,
        "record_count": record_count,
        "distinct_states": distinct_states,
        "distinct_districts": distinct_districts,
        "actual_date_min": actual_min_d.isoformat(),
        "actual_date_max": actual_max_d.isoformat(),
        "includes_partial_2026": includes_2026,
    }

    # 2. Historical Price Trends (daily if span <= 120 days, otherwise observed YYYY-MM)
    span_days = (actual_max_d - actual_min_d).days
    if span_days <= 120:
        trend_df = (
            df_filtered.groupby("_date", as_index=False)
            .agg(
                Min_Modal_Price=("Modal_Price", "min"),
                Mean_Modal_Price=("Modal_Price", "mean"),
                Median_Modal_Price=("Modal_Price", "median"),
                Max_Modal_Price=("Modal_Price", "max"),
                Observations=("Modal_Price", "count"),
            )
            .sort_values("_date")
            .rename(columns={"_date": "Period"})
        )
        trend_df["Period"] = trend_df["Period"].astype(str)
    else:
        ym = df_filtered["_dt"].dt.strftime("%Y-%m")
        trend_df = (
            df_filtered.assign(_ym=ym)
            .groupby("_ym", as_index=False)
            .agg(
                Min_Modal_Price=("Modal_Price", "min"),
                Mean_Modal_Price=("Modal_Price", "mean"),
                Median_Modal_Price=("Modal_Price", "median"),
                Max_Modal_Price=("Modal_Price", "max"),
                Observations=("Modal_Price", "count"),
            )
            .sort_values("_ym")
            .rename(columns={"_ym": "Period"})
        )
    for col in ["Min_Modal_Price", "Mean_Modal_Price", "Median_Modal_Price", "Max_Modal_Price"]:
        trend_df[col] = trend_df[col].round(2)

    # 3. Crop-wise Comparison across 9 approved commodities (within active geo+date slice)
    crop_comp_df = (
        df_geo_period.groupby("Crop_Display", as_index=False)
        .agg(
            Min_Modal_Price=("Modal_Price", "min"),
            Median_Modal_Price=("Modal_Price", "median"),
            Mean_Modal_Price=("Modal_Price", "mean"),
            Max_Modal_Price=("Modal_Price", "max"),
            Records=("Modal_Price", "count"),
        )
        .rename(columns={"Crop_Display": "Crop"})
        .sort_values("Median_Modal_Price", ascending=False)
        .reset_index(drop=True)
    )
    for col in ["Min_Modal_Price", "Median_Modal_Price", "Mean_Modal_Price", "Max_Modal_Price"]:
        crop_comp_df[col] = crop_comp_df[col].round(2)

    # 4. State-wise Market Summary (for selected commodity & date range, ignoring Market filter when useful or using df_filtered)
    state_df = (
        df_filtered.groupby("State", as_index=False)
        .agg(
            Distinct_Markets=("Market_Norm", "nunique"),
            Records=("Modal_Price", "count"),
            Mean_Modal_Price=("Modal_Price", "mean"),
            Median_Modal_Price=("Modal_Price", "median"),
            Min_Modal_Price=("Modal_Price", "min"),
            Max_Modal_Price=("Modal_Price", "max"),
        )
        .sort_values("Records", ascending=False)
        .reset_index(drop=True)
    )
    for col in ["Mean_Modal_Price", "Median_Modal_Price", "Min_Modal_Price", "Max_Modal_Price"]:
        state_df[col] = state_df[col].round(2)

    # 5. Inter-Mandi Ranking retaining State & District context
    mkt_df = (
        df_filtered.groupby(["State", "District", "Market_Norm"], as_index=False)
        .agg(
            Observations=("Modal_Price", "count"),
            Mean_Modal_Price=("Modal_Price", "mean"),
            Median_Modal_Price=("Modal_Price", "median"),
            Min_Modal_Price=("Modal_Price", "min"),
            Max_Modal_Price=("Modal_Price", "max"),
        )
        .sort_values("Observations", ascending=False)
        .reset_index(drop=True)
    )
    mkt_df["Market_Label"] = mkt_df["Market_Norm"] + " (" + mkt_df["District"] + ", " + mkt_df["State"] + ")"
    for col in ["Mean_Modal_Price", "Median_Modal_Price", "Min_Modal_Price", "Max_Modal_Price"]:
        mkt_df[col] = mkt_df[col].round(2)

    # 6. Reporting Frequency & Active Mandis (NEVER fabricated quintal supply)
    freq_ym = df_filtered["_dt"].dt.strftime("%Y-%m")
    freq_df = (
        df_filtered.assign(_ym=freq_ym)
        .groupby("_ym", as_index=False)
        .agg(
            Price_Records=("Modal_Price", "count"),
            Active_Markets=("Market_Norm", "nunique"),
        )
        .sort_values("_ym")
        .rename(columns={"_ym": "Period"})
    )

    # 7. Seasonal & Quarterly Patterns (Observed data only)
    seasonal_df = (
        df_filtered.groupby("Season", as_index=False)
        .agg(
            Records=("Modal_Price", "count"),
            Mean_Modal_Price=("Modal_Price", "mean"),
            Median_Modal_Price=("Modal_Price", "median"),
            Min_Modal_Price=("Modal_Price", "min"),
            Max_Modal_Price=("Modal_Price", "max"),
        )
        .reset_index(drop=True)
    )
    for col in ["Mean_Modal_Price", "Median_Modal_Price", "Min_Modal_Price", "Max_Modal_Price"]:
        seasonal_df[col] = seasonal_df[col].round(2)

    quarterly_df = (
        df_filtered.groupby("_quarter", as_index=False)
        .agg(
            Records=("Modal_Price", "count"),
            Mean_Modal_Price=("Modal_Price", "mean"),
            Median_Modal_Price=("Modal_Price", "median"),
        )
        .rename(columns={"_quarter": "Quarter"})
        .sort_values("Quarter")
        .reset_index(drop=True)
    )
    for col in ["Mean_Modal_Price", "Median_Modal_Price"]:
        quarterly_df[col] = quarterly_df[col].round(2)

    return {
        "has_data": True,
        "commodity_display": display_comm,
        "commodity_canonical": canon_comm,
        "filters": {
            "state": state,
            "district": district,
            "market": market,
            "start_date": d_min,
            "end_date": d_max,
        },
        "kpis": kpis,
        "price_trends_df": trend_df,
        "crop_comparison_df": crop_comp_df,
        "state_summary_df": state_df,
        "market_ranking_df": mkt_df,
        "reporting_frequency_df": freq_df,
        "seasonal_df": seasonal_df,
        "quarterly_df": quarterly_df,
    }
