"""
FarmSathi Pro – Data Processing Package
=========================================
Phase 2: Historical Mandi Price Dataset Integration & Preprocessing Foundation.

Modules:
- load_datasets: Load, inspect and verify raw Parquet datasets.
- merge_datasets: Combine multi-year datasets and filter target crops.
- clean_data: Validate missing values, inspect price anomalies, document quality.
- validate_data: Comprehensive quality audits, coverage metrics, integrity checks.
- generate_reports: Export diagnostic CSV reports.
"""
from pathlib import Path

# Project paths relative to project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "datasets" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "datasets" / "processed"
REPORTS_DIR = PROJECT_ROOT / "datasets" / "reports"

# Confirmed raw dataset years
RAW_YEARS = [2015, 2020, 2025, 2026]

# Initial nine selected agricultural commodities
SELECTED_CROPS = [
    "Paddy (Dhan)(Common)",
    "Wheat",
    "Maize",
    "Cotton",
    "Soyabean",
    "Arhar (Tur/Red Gram)(Whole)",
    "Potato",
    "Onion",
    "Tomato",
]

# Dataset column schema
EXPECTED_COLUMNS = [
    "State",
    "District",
    "Market",
    "Commodity",
    "Variety",
    "Grade",
    "Arrival_Date",
    "Min_Price",
    "Max_Price",
    "Modal_Price",
    "Commodity_Code",
]

TARGET_COLUMN = "Modal_Price"

__all__ = [
    "PROJECT_ROOT",
    "RAW_DIR",
    "PROCESSED_DIR",
    "REPORTS_DIR",
    "RAW_YEARS",
    "SELECTED_CROPS",
    "EXPECTED_COLUMNS",
    "TARGET_COLUMN",
]
