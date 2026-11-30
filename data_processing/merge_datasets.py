"""
FarmSathi Pro – Dataset Merging & Crop Filtering Module
=======================================================
Combines multi-year Parquet files into a unified dataset with an added `Year` column,
and filters the 9 selected agricultural commodities into a focused modeling dataset.
Optimized for memory efficiency via streaming PyArrow row groups and Pandas.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from data_processing import (
    EXPECTED_COLUMNS,
    PROCESSED_DIR,
    RAW_DIR,
    RAW_YEARS,
    SELECTED_CROPS,
)
from data_processing.load_datasets import get_raw_dataset_paths

logger = logging.getLogger("FarmSathi.DatasetMerger")
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter("[%(asctime)s] [%(levelname)s] %(name)s: %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


def extract_year_from_arrival_date(table: pa.Table) -> pa.Array:
    """
    Extract integer Year from the Arrival_Date column in a PyArrow Table.
    Supports date32, timestamp, and ISO string date formats.
    """
    arrival_col = table["Arrival_Date"]
    
    if pa.types.is_date(arrival_col.type) or pa.types.is_timestamp(arrival_col.type):
        return pc.year(arrival_col).cast(pa.int32())
    else:
        # Fallback for string/object
        str_col = arrival_col.cast(pa.string())
        return pc.utf8_slice_codeunits(str_col, 0, 4).cast(pa.int32())


def merge_and_filter_datasets(
    raw_dir: Optional[Path] = None,
    processed_dir: Optional[Path] = None,
    crops: Optional[List[str]] = None,
) -> Tuple[Path, Path, Dict[str, int]]:
    """
    Merge all raw yearly Parquet files into:
      1. `mandi_prices_all_years.parquet` (all 11 columns + `Year`)
      2. `mandi_prices_selected_crops.parquet` (filtered for selected commodities)

    Parameters:
        raw_dir: Directory containing raw Parquet files.
        processed_dir: Directory to save processed Parquet files.
        crops: List of exact commodity names to filter. Defaults to SELECTED_CROPS.

    Returns:
        Tuple of (all_years_path, selected_crops_path, summary_stats)
    """
    input_dir = Path(raw_dir) if raw_dir else RAW_DIR
    output_dir = Path(processed_dir) if processed_dir else PROCESSED_DIR
    target_crops = list(crops) if crops else list(SELECTED_CROPS)

    output_dir.mkdir(parents=True, exist_ok=True)
    all_years_path = output_dir / "mandi_prices_all_years.parquet"
    selected_crops_path = output_dir / "mandi_prices_selected_crops.parquet"

    raw_paths = get_raw_dataset_paths(input_dir)
    for year, path in raw_paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing required raw dataset for year {year}: {path}")

    logger.info("Starting memory-efficient multi-year dataset merging...")
    logger.info("Target crops for filtered dataset: %s", target_crops)

    total_records = 0
    records_per_year: Dict[int, int] = {}
    selected_records_per_year: Dict[int, int] = {}
    selected_tables: List[pa.Table] = []

    writer: Optional[pq.ParquetWriter] = None
    start_time = time.time()

    try:
        for year in RAW_YEARS:
            path = raw_paths[year]
            logger.info("Processing Year %d from %s...", year, path.name)
            yr_start = time.time()

            # Read full yearly table
            table = pq.read_table(path)
            yr_rows = len(table)
            records_per_year[year] = yr_rows
            total_records += yr_rows

            # Add Year column
            year_array = extract_year_from_arrival_date(table)
            table_with_year = table.append_column("Year", year_array)

            # Initialize ParquetWriter on first year using the schema with Year
            if writer is None:
                writer = pq.ParquetWriter(
                    all_years_path,
                    table_with_year.schema,
                    compression="snappy",
                )

            # Write row group for all_years dataset
            writer.write_table(table_with_year)

            # Filter for selected crops
            commodity_col = table_with_year["Commodity"]
            mask = pc.is_in(commodity_col, value_set=pa.array(target_crops))
            selected_table_year = table_with_year.filter(mask)
            selected_count = len(selected_table_year)
            selected_records_per_year[year] = selected_count
            selected_tables.append(selected_table_year)

            logger.info(
                "Year %d completed: %s total records, %s selected crop records (took %.2fs)",
                year,
                f"{yr_rows:,}",
                f"{selected_count:,}",
                time.time() - yr_start,
            )

    finally:
        if writer is not None:
            writer.close()
            logger.info("Saved combined dataset: %s (Size: %.2f MB)", all_years_path.name, all_years_path.stat().st_size / (1024 * 1024))

    # Combine selected crops tables and write to parquet
    logger.info("Concatenating selected crop records across all years...")
    combined_selected_table = pa.concat_tables(selected_tables)
    total_selected_records = len(combined_selected_table)

    pq.write_table(
        combined_selected_table,
        selected_crops_path,
        compression="snappy",
    )
    logger.info(
        "Saved selected crops dataset: %s (%s records, Size: %.2f MB)",
        selected_crops_path.name,
        f"{total_selected_records:,}",
        selected_crops_path.stat().st_size / (1024 * 1024),
    )

    elapsed_total = time.time() - start_time
    logger.info("Merging and filtering finished successfully in %.2f seconds.", elapsed_total)

    stats = {
        "total_records": total_records,
        "selected_records": total_selected_records,
        **{f"records_{yr}": records_per_year[yr] for yr in RAW_YEARS},
        **{f"selected_records_{yr}": selected_records_per_year[yr] for yr in RAW_YEARS},
    }

    return all_years_path, selected_crops_path, stats
