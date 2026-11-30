"""
FarmSathi Pro – Dataset Loading Module
=======================================
Handles locating, verifying, and reading raw Parquet files from Hugging Face.
Supports both PyArrow Tables and Pandas DataFrames.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Union

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from data_processing import EXPECTED_COLUMNS, RAW_DIR, RAW_YEARS

logger = logging.getLogger("FarmSathi.DataLoader")
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter("[%(asctime)s] [%(levelname)s] %(name)s: %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


def get_raw_dataset_paths(raw_dir: Optional[Path] = None) -> Dict[int, Path]:
    """
    Return dictionary mapping each expected year to its raw Parquet file path.
    """
    directory = Path(raw_dir) if raw_dir else RAW_DIR
    return {year: directory / f"mandi_daily_{year}.parquet" for year in RAW_YEARS}


def verify_raw_datasets(raw_dir: Optional[Path] = None) -> Dict[int, Dict[str, Union[bool, str, int, float]]]:
    """
    Verify existence, readability, and file size of all expected raw dataset files.
    """
    paths = get_raw_dataset_paths(raw_dir)
    status: Dict[int, Dict[str, Union[bool, str, int, float]]] = {}

    for year, path in paths.items():
        exists = path.is_file()
        file_size_mb = round(path.stat().st_size / (1024 * 1024), 2) if exists else 0.0
        
        row_count = 0
        is_readable = False
        error_msg = ""

        if exists:
            try:
                parquet_file = pq.ParquetFile(path)
                row_count = parquet_file.metadata.num_rows
                is_readable = True
            except Exception as e:
                error_msg = str(e)
                logger.error("Failed to read Parquet metadata for year %d: %s", year, e)
        else:
            logger.warning("Raw dataset file missing: %s", path)

        status[year] = {
            "exists": exists,
            "readable": is_readable,
            "path": str(path),
            "size_mb": file_size_mb,
            "record_count": row_count,
            "error": error_msg,
        }

    return status


def get_dataset_file_info(raw_dir: Optional[Path] = None) -> pd.DataFrame:
    """
    Return a summary DataFrame of the raw dataset files.
    """
    status = verify_raw_datasets(raw_dir)
    rows = []
    for year, s in status.items():
        rows.append({
            "Year": year,
            "Filename": Path(str(s["path"])).name,
            "Exists": s["exists"],
            "Readable": s["readable"],
            "Records": f"{s['record_count']:,}" if s["record_count"] else "0",
            "Size_MB": s["size_mb"],
        })
    return pd.DataFrame(rows)


def load_raw_dataset(
    year: int,
    columns: Optional[List[str]] = None,
    as_table: bool = False,
    raw_dir: Optional[Path] = None,
) -> Union[pd.DataFrame, pa.Table]:
    """
    Load a single raw year's dataset.

    Parameters:
        year: One of the supported raw years (2015, 2020, 2025, 2026).
        columns: Optional list of columns to read.
        as_table: If True, returns a pyarrow.Table (memory-efficient).
        raw_dir: Optional custom directory path.

    Returns:
        Pandas DataFrame or PyArrow Table.
    """
    paths = get_raw_dataset_paths(raw_dir)
    if year not in paths:
        raise ValueError(f"Unsupported year {year}. Expected one of {RAW_YEARS}")

    path = paths[year]
    if not path.is_file():
        raise FileNotFoundError(f"Raw dataset file not found: {path}")

    cols_to_read = columns if columns else EXPECTED_COLUMNS
    logger.info("Loading raw dataset for year %d from %s...", year, path.name)

    if as_table:
        table = pq.read_table(path, columns=cols_to_read)
        logger.info("Loaded %s records for year %d (PyArrow Table)", f"{len(table):,}", year)
        return table
    else:
        df = pd.read_parquet(path, columns=cols_to_read, engine="pyarrow")
        logger.info("Loaded %s records for year %d (Pandas DataFrame)", f"{len(df):,}", year)
        return df


def load_all_raw_datasets(
    columns: Optional[List[str]] = None,
    raw_dir: Optional[Path] = None,
) -> Dict[int, pd.DataFrame]:
    """
    Load all available raw datasets into a dictionary of {year: DataFrame}.
    """
    datasets: Dict[int, pd.DataFrame] = {}
    for year in RAW_YEARS:
        try:
            df = load_raw_dataset(year, columns=columns, as_table=False, raw_dir=raw_dir)
            datasets[year] = df
        except Exception as e:
            logger.error("Could not load dataset for %d: %s", year, e)
    return datasets
