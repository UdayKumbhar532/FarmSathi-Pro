"""
FarmSathi Pro – Mandi Dataset Preparation Script
=================================================
Phase 2 Data Engineering Pipeline:
1. Verifies raw Parquet files (2015, 2020, 2025, 2026).
2. Merges all years into `mandi_prices_all_years.parquet` with `Year` column added.
3. Filters nine target commodities into `mandi_prices_selected_crops.parquet`.
4. Executes comprehensive quality audits and validation checks.
5. Exports analytical and diagnostic CSV reports to `datasets/reports/` and `datasets/processed/`.
"""
from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

# Add project root to path for clean package imports
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_processing import (
    PROCESSED_DIR,
    RAW_DIR,
    RAW_YEARS,
    REPORTS_DIR,
    SELECTED_CROPS,
)
from data_processing.generate_reports import generate_all_reports
from data_processing.load_datasets import verify_raw_datasets
from data_processing.merge_datasets import merge_and_filter_datasets
from data_processing.validate_data import validate_dataset
import pyarrow.parquet as pq

# Setup structured console logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("FarmSathi.PrepareMandiDataset")


def print_banner(title: str) -> None:
    sep = "=" * 78
    print(f"\n{sep}\n  {title}\n{sep}")


def print_section(title: str) -> None:
    print(f"\n--- {title} ---")


def main() -> int:
    start_time = time.time()
    print_banner("FARMSATHI PRO: MANDI DATASET PREPARATION PIPELINE (PHASE 2)")

    # ─────────────────────────────────────────────────────────────
    # STEP 1: VERIFY RAW DATASET AVAILABILITY
    # ─────────────────────────────────────────────────────────────
    print_section("STEP 1: Verifying Raw Parquet Files")
    status = verify_raw_datasets(RAW_DIR)

    all_exist = True
    total_raw_records = 0

    print(f"{'Year':<8} {'Filename':<30} {'Status':<12} {'Size (MB)':<12} {'Records':<15}")
    print("-" * 78)

    for year in RAW_YEARS:
        s = status[year]
        filename = Path(str(s["path"])).name
        exists_str = "Found [OK]" if s["exists"] and s["readable"] else "MISSING"
        size_str = f"{s['size_mb']:.2f} MB"
        rec_str = f"{s['record_count']:,}" if s["record_count"] else "0"

        if not s["exists"] or not s["readable"]:
            all_exist = False

        total_raw_records += int(s["record_count"])
        print(f"{year:<8} {filename:<30} {exists_str:<12} {size_str:<12} {rec_str:<15}")

    print("-" * 78)
    print(f"Total Raw Records to Process: {total_raw_records:,}\n")

    if not all_exist:
        logger.error("Aborting: One or more required raw Parquet datasets are missing in %s", RAW_DIR)
        return 1

    # ─────────────────────────────────────────────────────────────
    # STEP 2: MERGE ALL YEARS & FILTER SELECTED CROPS
    # ─────────────────────────────────────────────────────────────
    print_section("STEP 2: Merging All Years & Filtering Target Crops")
    all_years_file, selected_crops_file, stats = merge_and_filter_datasets(
        raw_dir=RAW_DIR,
        processed_dir=PROCESSED_DIR,
        crops=SELECTED_CROPS,
    )

    print(f"\nCombined Dataset Generated: {all_years_file.name}")
    print(f"  • Destination: {all_years_file}")
    print(f"  • Total Records: {stats['total_records']:,}")
    print(f"  • Added Column: 'Year' (derived from Arrival_Date)")
    print(f"  • File Size: {all_years_file.stat().st_size / (1024 * 1024):.2f} MB")

    print(f"\nSelected Crops Dataset Generated: {selected_crops_file.name}")
    print(f"  • Destination: {selected_crops_file}")
    print(f"  • Selected Records: {stats['selected_records']:,}")
    print(f"  • File Size: {selected_crops_file.stat().st_size / (1024 * 1024):.2f} MB")

    # ─────────────────────────────────────────────────────────────
    # STEP 3: EXECUTE COMPREHENSIVE DATA QUALITY AUDIT
    # ─────────────────────────────────────────────────────────────
    print_section("STEP 3: Comprehensive Data Quality Validation")
    logger.info("Auditing selected crops dataset for predictive modeling readiness...")

    table_selected = pq.read_table(selected_crops_file)
    val_report = validate_dataset(table_selected, dataset_name="mandi_prices_selected_crops.parquet")

    # Display Quality Metrics
    print("\nQuality Audit Summary (Selected Crops):")
    print(f"  • Total Records: {val_report['total_records']:,}")
    print(f"  • Target Variable ('Modal_Price') Missing: {val_report['modal_price_missing']}")
    print(f"  • Duplicate Records: {val_report['duplicate_records']:,} ({val_report['duplicate_percentage']}%)")
    print(f"  • Date Range: {val_report['date_coverage']['earliest_date']} to {val_report['date_coverage']['latest_date']}")
    print(f"  • Unique Trading Days: {val_report['date_coverage']['total_unique_days']:,}")
    print(f"  • Geographical Coverage:")
    print(f"      - States Covered: {val_report['geographic_coverage']['total_states']}")
    print(f"      - Districts Covered: {val_report['geographic_coverage']['total_districts']}")
    print(f"      - Mandis / Markets Covered: {val_report['geographic_coverage']['total_markets']}")

    # Display Price Sanity
    price_stats = val_report["price_integrity"]["column_stats"]
    print("\nPrice Sanity & Boundary Audit:")
    for col in ["Min_Price", "Max_Price", "Modal_Price"]:
        if col in price_stats:
            cs = price_stats[col]
            print(f"  • {col:<12}: Min=₹{cs['min']:,.2f} | Max=₹{cs['max']:,.2f} | Median=₹{cs['median']:,.2f} | Negatives={cs['negatives']} | Missing={cs['missing']:,} ({cs['missing_pct']}%)")

    # Display Selected Crops Volume Distribution
    print_section("STEP 4: Selected Commodities Volume Distribution")
    crop_counts = val_report["commodity_coverage"]["selected_crops_counts"]
    total_selected = val_report["total_records"]

    print(f"{'Commodity Name':<35} {'Record Count':<18} {'Share %':<10}")
    print("-" * 65)
    for crop in sorted(crop_counts.keys(), key=lambda c: crop_counts[c], reverse=True):
        cnt = crop_counts[crop]
        pct = (cnt / total_selected * 100) if total_selected > 0 else 0.0
        print(f"{crop:<35} {cnt:<18,} {pct:>6.2f}%")
    print("-" * 65)
    print(f"{'TOTAL SELECTED CROPS':<35} {total_selected:<18,} 100.00%\n")

    # ─────────────────────────────────────────────────────────────
    # STEP 5: GENERATE STRUCTURED CSV REPORTS
    # ─────────────────────────────────────────────────────────────
    print_section("STEP 5: Generating Analytical CSV Reports")
    reports = generate_all_reports(RAW_DIR, PROCESSED_DIR, REPORTS_DIR)

    for name, path in reports.items():
        print(f"  • [{name}]: {path} ({path.stat().st_size / 1024:.1f} KB)")

    elapsed = time.time() - start_time
    print_banner(f"PIPELINE COMPLETED SUCCESSFULLY IN {elapsed:.2f} SECONDS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
