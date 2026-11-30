"""
FarmSathi Pro – Data Cleaning & Integrity Inspection Module
============================================================
Audits missing values, validates price boundaries, checks date formats,
and documents data quality without silently discarding records.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional, Union

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

logger = logging.getLogger("FarmSathi.DataCleaner")
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter("[%(asctime)s] [%(levelname)s] %(name)s: %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


def inspect_missing_values(table_or_df: Union[pa.Table, pd.DataFrame]) -> pd.DataFrame:
    """
    Generate a detailed missing-value profile for all columns.
    Reports: Column, Data_Type, Null_Count, Valid_Count, Null_Percentage.
    """
    total_rows = len(table_or_df)
    results = []

    if isinstance(table_or_df, pa.Table):
        for col_name in table_or_df.column_names:
            col = table_or_df[col_name]
            nulls = col.null_count
            valid = total_rows - nulls
            pct = round((nulls / total_rows * 100), 4) if total_rows > 0 else 0.0
            results.append({
                "Column": col_name,
                "Data_Type": str(col.type),
                "Total_Records": total_rows,
                "Valid_Records": valid,
                "Missing_Records": nulls,
                "Missing_Percentage": pct,
                "Has_Missing": nulls > 0,
            })
    else:
        for col_name in table_or_df.columns:
            nulls = int(table_or_df[col_name].isna().sum())
            valid = total_rows - nulls
            pct = round((nulls / total_rows * 100), 4) if total_rows > 0 else 0.0
            results.append({
                "Column": col_name,
                "Data_Type": str(table_or_df[col_name].dtype),
                "Total_Records": total_rows,
                "Valid_Records": valid,
                "Missing_Records": nulls,
                "Missing_Percentage": pct,
                "Has_Missing": nulls > 0,
            })

    return pd.DataFrame(results)


def inspect_price_integrity(table_or_df: Union[pa.Table, pd.DataFrame]) -> Dict[str, Any]:
    """
    Perform deep sanity validation on price columns (Min_Price, Max_Price, Modal_Price).
    Audits:
      - Negative prices
      - Zero prices
      - Inverted prices (Min_Price > Modal_Price or Modal_Price > Max_Price)
      - Statistical quantiles and ranges
    """
    df = table_or_df.to_pandas() if isinstance(table_or_df, pa.Table) else table_or_df

    price_cols = ["Min_Price", "Max_Price", "Modal_Price"]
    summary: Dict[str, Any] = {
        "total_records": len(df),
        "column_stats": {},
        "anomaly_counts": {},
    }

    for col in price_cols:
        if col not in df.columns:
            continue
        series = df[col]
        valid_series = series.dropna()

        negatives = int((valid_series < 0).sum())
        zeros = int((valid_series == 0).sum())
        nulls = int(series.isna().sum())

        summary["column_stats"][col] = {
            "missing": nulls,
            "missing_pct": round(nulls / len(df) * 100, 3) if len(df) > 0 else 0.0,
            "negatives": negatives,
            "zeros": zeros,
            "min": float(valid_series.min()) if len(valid_series) > 0 else None,
            "max": float(valid_series.max()) if len(valid_series) > 0 else None,
            "mean": round(float(valid_series.mean()), 2) if len(valid_series) > 0 else None,
            "median": round(float(valid_series.median()), 2) if len(valid_series) > 0 else None,
        }

    # Cross-price consistency check (when all three prices are non-null)
    complete_prices = df.dropna(subset=price_cols)
    min_gt_modal = int((complete_prices["Min_Price"] > complete_prices["Modal_Price"]).sum())
    modal_gt_max = int((complete_prices["Modal_Price"] > complete_prices["Max_Price"]).sum())
    min_gt_max = int((complete_prices["Min_Price"] > complete_prices["Max_Price"]).sum())

    summary["anomaly_counts"] = {
        "min_greater_than_modal": min_gt_modal,
        "modal_greater_than_max": modal_gt_max,
        "min_greater_than_max": min_gt_max,
        "evaluated_complete_triplets": len(complete_prices),
    }

    return summary


def inspect_date_coverage(table_or_df: Union[pa.Table, pd.DataFrame]) -> Dict[str, Any]:
    """
    Validate Arrival_Date coverage, boundaries, and formats.
    """
    df = table_or_df.to_pandas() if isinstance(table_or_df, pa.Table) else table_or_df
    date_col = pd.to_datetime(df["Arrival_Date"], errors="coerce")

    invalid_dates = int(date_col.isna().sum())
    min_date = str(date_col.min().date()) if not date_col.empty and date_col.notna().any() else "N/A"
    max_date = str(date_col.max().date()) if not date_col.empty and date_col.notna().any() else "N/A"

    years_present = sorted(date_col.dt.year.dropna().unique().astype(int).tolist()) if not date_col.empty else []

    return {
        "invalid_or_null_dates": invalid_dates,
        "earliest_date": min_date,
        "latest_date": max_date,
        "years_present": years_present,
        "total_unique_days": int(date_col.dt.date.nunique()),
    }
