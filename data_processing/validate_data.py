"""
FarmSathi Pro – Dataset Validation Module
==========================================
Executes comprehensive data quality audits:
- Missing value analysis across all columns
- Duplicate record detection
- Temporal boundary checks and date validity
- Price range sanity and anomaly counts
- Geographical coverage (States, Districts, Mandis)
- Commodity volume distributions
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from data_processing import SELECTED_CROPS
from data_processing.clean_data import (
    inspect_date_coverage,
    inspect_missing_values,
    inspect_price_integrity,
)

logger = logging.getLogger("FarmSathi.DataValidator")
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter("[%(asctime)s] [%(levelname)s] %(name)s: %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


def validate_dataset(
    table_or_df: Union[pa.Table, pd.DataFrame],
    dataset_name: str = "Dataset",
    selected_crops: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Run an end-to-end quality validation suite on a Mandi Price dataset.
    """
    logger.info("Executing comprehensive quality validation on %s...", dataset_name)
    df = table_or_df.to_pandas() if isinstance(table_or_df, pa.Table) else table_or_df
    total_records = len(df)

    # 1. Missing Values
    missing_df = inspect_missing_values(df)
    modal_price_missing = int(df["Modal_Price"].isna().sum()) if "Modal_Price" in df.columns else total_records

    # 2. Duplicate Records
    duplicate_count = int(df.duplicated().sum())
    duplicate_pct = round(duplicate_count / total_records * 100, 4) if total_records > 0 else 0.0

    # 3. Date Integrity & Boundaries
    date_info = inspect_date_coverage(df)

    # 4. Price Integrity
    price_info = inspect_price_integrity(df)

    # 5. Geographic Coverage
    states_count = int(df["State"].nunique()) if "State" in df.columns else 0
    districts_count = int(df["District"].nunique()) if "District" in df.columns else 0
    markets_count = int(df["Market"].nunique()) if "Market" in df.columns else 0

    # 6. Commodity Coverage & Selected Crops Breakdown
    target_crops = selected_crops or SELECTED_CROPS
    commodities_count = int(df["Commodity"].nunique()) if "Commodity" in df.columns else 0

    crop_counts = {}
    if "Commodity" in df.columns:
        counts = df["Commodity"].value_counts()
        for crop in target_crops:
            crop_counts[crop] = int(counts.get(crop, 0))

    # 7. Year-wise Distribution
    year_counts = {}
    if "Year" in df.columns:
        yr_vc = df["Year"].value_counts().sort_index()
        for yr, cnt in yr_vc.items():
            year_counts[int(yr)] = int(cnt)
    elif "Arrival_Date" in df.columns:
        yrs = pd.to_datetime(df["Arrival_Date"]).dt.year.value_counts().sort_index()
        for yr, cnt in yrs.items():
            year_counts[int(yr)] = int(cnt)

    validation_result: Dict[str, Any] = {
        "dataset_name": dataset_name,
        "total_records": total_records,
        "total_columns": len(df.columns),
        "column_names": list(df.columns),
        "missing_values_summary": missing_df.to_dict(orient="records"),
        "modal_price_missing": modal_price_missing,
        "duplicate_records": duplicate_count,
        "duplicate_percentage": duplicate_pct,
        "date_coverage": date_info,
        "price_integrity": price_info,
        "geographic_coverage": {
            "total_states": states_count,
            "total_districts": districts_count,
            "total_markets": markets_count,
        },
        "commodity_coverage": {
            "total_commodities": commodities_count,
            "selected_crops_counts": crop_counts,
            "total_selected_crop_records": sum(crop_counts.values()),
        },
        "year_distribution": year_counts,
    }

    logger.info(
        "Validation completed for %s: %s records, %d states, %d markets, %s duplicate rows.",
        dataset_name,
        f"{total_records:,}",
        states_count,
        markets_count,
        f"{duplicate_count:,}",
    )

    return validation_result
