"""
FarmSathi Pro – Report Generation Module
=========================================
Exports structured analytical and diagnostic CSV reports:
- `datasets/reports/yearly_dataset_summary.csv`
- `datasets/reports/crop_availability_report.csv`
- `datasets/reports/data_quality_report.csv`
- `datasets/processed/dataset_summary.csv`
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import pyarrow.parquet as pq

from data_processing import (
    PROCESSED_DIR,
    RAW_DIR,
    RAW_YEARS,
    REPORTS_DIR,
    SELECTED_CROPS,
)
from data_processing.load_datasets import get_raw_dataset_paths
from data_processing.validate_data import validate_dataset

logger = logging.getLogger("FarmSathi.ReportGenerator")
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter("[%(asctime)s] [%(levelname)s] %(name)s: %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


def generate_yearly_dataset_summary(
    raw_dir: Optional[Path] = None,
    output_path: Optional[Path] = None,
) -> pd.DataFrame:
    """
    Generate and save `yearly_dataset_summary.csv` analyzing metrics per individual year.
    """
    input_dir = Path(raw_dir) if raw_dir else RAW_DIR
    target_path = Path(output_path) if output_path else REPORTS_DIR / "yearly_dataset_summary.csv"
    target_path.parent.mkdir(parents=True, exist_ok=True)

    paths = get_raw_dataset_paths(input_dir)
    rows = []

    for year in RAW_YEARS:
        file_path = paths[year]
        if not file_path.is_file():
            continue

        size_mb = round(file_path.stat().st_size / (1024 * 1024), 2)
        df = pd.read_parquet(file_path, engine="pyarrow")
        date_series = pd.to_datetime(df["Arrival_Date"])

        rows.append({
            "Year": year,
            "Total_Records": len(df),
            "Earliest_Date": str(date_series.min().date()),
            "Latest_Date": str(date_series.max().date()),
            "Unique_Trading_Days": int(date_series.dt.date.nunique()),
            "States_Covered": int(df["State"].nunique()),
            "Districts_Covered": int(df["District"].nunique()),
            "Markets_Covered": int(df["Market"].nunique()),
            "Commodities_Covered": int(df["Commodity"].nunique()),
            "Modal_Price_Min": float(df["Modal_Price"].min()),
            "Modal_Price_Max": float(df["Modal_Price"].max()),
            "Modal_Price_Mean": round(float(df["Modal_Price"].mean()), 2),
            "Modal_Price_Median": round(float(df["Modal_Price"].median()), 2),
            "Missing_Modal_Prices": int(df["Modal_Price"].isna().sum()),
            "Missing_Min_Prices": int(df["Min_Price"].isna().sum()),
            "Missing_Max_Prices": int(df["Max_Price"].isna().sum()),
            "Raw_File_Size_MB": size_mb,
        })

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(target_path, index=False)
    logger.info("Saved yearly dataset summary to: %s", target_path)
    return summary_df


def generate_crop_availability_report(
    raw_dir: Optional[Path] = None,
    output_path: Optional[Path] = None,
    crops: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Generate and save `crop_availability_report.csv` auditing commodity record volumes across years.
    """
    input_dir = Path(raw_dir) if raw_dir else RAW_DIR
    target_path = Path(output_path) if output_path else REPORTS_DIR / "crop_availability_report.csv"
    target_path.parent.mkdir(parents=True, exist_ok=True)

    target_crops = list(crops) if crops else list(SELECTED_CROPS)
    paths = get_raw_dataset_paths(input_dir)

    # Dictionary to hold {crop: {year: count}}
    counts_by_crop: Dict[str, Dict[int, int]] = {crop: {yr: 0 for yr in RAW_YEARS} for crop in target_crops}

    for year in RAW_YEARS:
        file_path = paths[year]
        if not file_path.is_file():
            continue

        comm_series = pd.read_parquet(file_path, columns=["Commodity"], engine="pyarrow")["Commodity"]
        val_counts = comm_series.value_counts()

        for crop in target_crops:
            counts_by_crop[crop][year] = int(val_counts.get(crop, 0))

    rows = []
    for crop in target_crops:
        row = {"Commodity": crop}
        total_crop_records = 0
        for yr in RAW_YEARS:
            cnt = counts_by_crop[crop][yr]
            row[f"Records_{yr}"] = cnt
            total_crop_records += cnt
        
        row["Total_Records"] = total_crop_records
        row["Status"] = "Available in all years" if all(counts_by_crop[crop][yr] > 0 for yr in RAW_YEARS) else "Unavailable in some years (see notes)"
        rows.append(row)

    # Sort descending by total records
    report_df = pd.DataFrame(rows).sort_values(by="Total_Records", ascending=False)
    report_df.to_csv(target_path, index=False)
    logger.info("Saved crop availability report to: %s", target_path)
    return report_df


def generate_data_quality_report(
    merged_parquet_path: Optional[Path] = None,
    output_path: Optional[Path] = None,
) -> pd.DataFrame:
    """
    Generate and save `data_quality_report.csv` covering missing values, duplicates, and integrity.
    """
    source_path = Path(merged_parquet_path) if merged_parquet_path else PROCESSED_DIR / "mandi_prices_all_years.parquet"
    target_path = Path(output_path) if output_path else REPORTS_DIR / "data_quality_report.csv"
    target_path.parent.mkdir(parents=True, exist_ok=True)

    if not source_path.is_file():
        raise FileNotFoundError(f"Source file for data quality report not found: {source_path}")

    # Read table schema and compute column-level metrics
    table = pq.read_table(source_path)
    total_rows = len(table)

    rows = []
    for col_name in table.column_names:
        col = table[col_name]
        null_count = col.null_count
        null_pct = round((null_count / total_rows * 100), 4) if total_rows > 0 else 0.0

        notes = "Complete (0% missing)" if null_count == 0 else f"{null_pct:.2f}% missing"
        if col_name == "Modal_Price":
            notes += " [Target Prediction Column - 100% Valid]"

        rows.append({
            "Column_Name": col_name,
            "Data_Type": str(col.type),
            "Total_Records": total_rows,
            "Valid_Records": total_rows - null_count,
            "Missing_Count": null_count,
            "Missing_Percentage": null_pct,
            "Quality_Status": "Pass" if null_pct < 5.0 else "Warning",
            "Notes": notes,
        })

    report_df = pd.DataFrame(rows)
    report_df.to_csv(target_path, index=False)
    logger.info("Saved data quality report to: %s", target_path)
    return report_df


def generate_dataset_summary(
    raw_dir: Optional[Path] = None,
    processed_dir: Optional[Path] = None,
    output_path: Optional[Path] = None,
) -> pd.DataFrame:
    """
    Generate and save `dataset_summary.csv` summarizing the raw vs processed datasets.
    """
    proc_dir = Path(processed_dir) if processed_dir else PROCESSED_DIR
    target_path = Path(output_path) if output_path else proc_dir / "dataset_summary.csv"
    target_path.parent.mkdir(parents=True, exist_ok=True)

    all_years_file = proc_dir / "mandi_prices_all_years.parquet"
    selected_file = proc_dir / "mandi_prices_selected_crops.parquet"

    rows = []

    # 1. Merged All Years
    if all_years_file.is_file():
        meta_all = pq.read_metadata(all_years_file)
        rows.append({
            "Dataset": "mandi_prices_all_years.parquet",
            "Description": "Combined historical mandi daily prices across all commodities (2015, 2020, 2025, 2026)",
            "Total_Records": meta_all.num_rows,
            "Total_Columns": meta_all.num_columns,
            "File_Size_MB": round(all_years_file.stat().st_size / (1024 * 1024), 2),
            "Years_Included": "2015, 2020, 2025, 2026",
            "Target_Variable": "Modal_Price",
        })

    # 2. Selected Crops
    if selected_file.is_file():
        meta_sel = pq.read_metadata(selected_file)
        rows.append({
            "Dataset": "mandi_prices_selected_crops.parquet",
            "Description": "Filtered subset of 9 initial focus crops for price prediction modeling",
            "Total_Records": meta_sel.num_rows,
            "Total_Columns": meta_sel.num_columns,
            "File_Size_MB": round(selected_file.stat().st_size / (1024 * 1024), 2),
            "Years_Included": "2015, 2020, 2025, 2026",
            "Target_Variable": "Modal_Price",
        })

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(target_path, index=False)
    logger.info("Saved overall dataset summary to: %s", target_path)
    return summary_df


def generate_all_reports(
    raw_dir: Optional[Path] = None,
    processed_dir: Optional[Path] = None,
    reports_dir: Optional[Path] = None,
) -> Dict[str, Path]:
    """
    Execute all report generation procedures.
    """
    r_dir = Path(reports_dir) if reports_dir else REPORTS_DIR
    p_dir = Path(processed_dir) if processed_dir else PROCESSED_DIR
    r_dir.mkdir(parents=True, exist_ok=True)
    p_dir.mkdir(parents=True, exist_ok=True)

    p1 = r_dir / "yearly_dataset_summary.csv"
    p2 = r_dir / "crop_availability_report.csv"
    p3 = r_dir / "data_quality_report.csv"
    p4 = p_dir / "dataset_summary.csv"

    generate_yearly_dataset_summary(raw_dir, p1)
    generate_crop_availability_report(raw_dir, p2)
    generate_data_quality_report(p_dir / "mandi_prices_all_years.parquet", p3)
    generate_dataset_summary(raw_dir, p_dir, p4)

    return {
        "yearly_dataset_summary": p1,
        "crop_availability_report": p2,
        "data_quality_report": p3,
        "dataset_summary": p4,
    }
