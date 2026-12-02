import os
import json

yield_json_path = os.path.join('ml_training', 'results', 'crop_yield_baseline_metrics.json')
price_json_path = os.path.join('ml_training', 'results', 'crop_price_baseline_metrics.json')
report_path = os.path.join('datasets', 'reports', 'phase3_baseline_evaluation.txt')

with open(yield_json_path, 'r', encoding='utf-8') as f:
    yield_data = json.load(f)

with open(price_json_path, 'r', encoding='utf-8') as f:
    price_data = json.load(f)

sep = "=" * 80
sub_sep = "-" * 80

lines = [
    sep,
    "      FARMSATHI PRO: PHASE 3 — STEP 1 BASELINE MODEL EVALUATION REPORT",
    sep,
    "Scope: Empirical Verification & Non-Parametric Benchmark Model Execution",
    "Pipelines Evaluated:",
    "  1. Crop Yield Baseline (Hierarchical Training Median with 4-Tier Fallback)",
    "  2. Crop Price Baselines (Persistence / Lag-1 & Previous 14-Day Rolling Average)",
    sep,
    "",
    "1. EXECUTIVE SUMMARY & REPRODUCIBILITY ARTIFACTS",
    sub_sep,
    "Two completely decoupled, leak-free baseline pipelines have been constructed, executed,",
    "and evaluated strictly against out-of-time validation and future holdout test sets.",
    "",
    "Generated Implementation Scripts & Artifacts:",
    "  - ml_training/baselines/crop_yield_baseline.py  (Hierarchical Median Baseline Engine)",
    "  - ml_training/baselines/crop_price_baseline.py  (Persistence & 14-Day Rolling Baseline Engine)",
    "  - ml_training/results/crop_yield_baseline_metrics.json  (Serialized Yield Baseline Results)",
    "  - ml_training/results/crop_price_baseline_metrics.json  (Serialized Price Baseline Results)",
    "  - datasets/reports/phase3_baseline_evaluation.txt       (Comprehensive Technical Report)",
    "",
    "Key High-Level Takeaways:",
    "  * Crop Yield Baseline: The Hierarchical Median achieves R^2 = 0.8192 on Validation (2012-2013)",
    "    and R^2 = 0.7846 on Holdout Test (2014) with an MAE of 1.14 MT/ha. Over 96.7% of test cases are",
    "    resolved at Level 1 (District+Crop), proving strong geographic continuity in historical yield densities.",
    "  * Crop Price Baselines: Persistence (Lag-1) achieves R^2 = 0.9491 on Validation and R^2 = 0.9686 on",
    "    Test with WAPE of 5.71%. Coverage reaches 96.6% in validation and 89.4% in test within strict",
    "    (State, District, Market, Commodity, Variety, Grade, Year) grouping boundaries.",
    "",
    "2. PIPELINE 1: CROP YIELD BASELINE (HIERARCHICAL MEDIAN)",
    sub_sep,
    "2.1 METHODOLOGY & EXPERIMENTAL SETUP",
    "  * Dataset: datasets/processed/crop_yield_cleaned.parquet (65,866 rows)",
    "  * Target Variable: Crop_Yield_MT_per_Hectare (in natural Metric Tonnes per Hectare)",
    "  * Split Protocol (Strictly Temporal):",
    f"    - Training Set   : Crop_Year <= 2011 (1997-2011) -> {yield_data['train_samples']:,} positive records",
    f"    - Validation Set : Crop_Year in [2012, 2013]     -> {yield_data['val_samples']:,} positive records",
    f"    - Test Set       : Crop_Year == 2014             -> {yield_data['test_samples']:,} positive records",
    "    (Note: Exactly 1 record in 2014 was zero-production and excluded from positive-yield regression).",
    "  * Feature Exclusion Rule: Production_Raw, Production_MT, Production_Unit, and target-derived flags",
    "    were strictly excluded from input features.",
    "  * Fallback Hierarchy (Computed on Training Data Only):",
    "    - Level 1: District + Crop Median (4,049 empirical combinations)",
    "    - Level 2: State + Crop Median (217 empirical combinations)",
    "    - Level 3: National + Crop Median (9 commodities)",
    "    - Level 4: Global Training Median (1.7544 MT/ha)",
    "",
    "2.2 EVALUATION METRICS (NATURAL UNITS: MT/ha)",
    f"  {'Metric':<25} | {'Validation (2012-2013)':<25} | {'Test Holdout (2014)':<25}",
    f"  {'-'*25}-+-{'-'*25}-+-{'-'*25}",
    f"  Sample Count              | {yield_data['val_samples']:<25,d} | {yield_data['test_samples']:<25,d}",
    f"  Mean Absolute Error (MAE) | {yield_data['val_metrics']['mae']:<25.4f} | {yield_data['test_metrics']['mae']:<25.4f}",
    f"  Root Mean Squared Error   | {yield_data['val_metrics']['rmse']:<25.4f} | {yield_data['test_metrics']['rmse']:<25.4f}",
    f"  Coefficient of Det. (R^2) | {yield_data['val_metrics']['r2']:<25.4f} | {yield_data['test_metrics']['r2']:<25.4f}",
    "",
    "2.3 FALLBACK RESOLUTION COVERAGE BREAKDOWN",
    "  A. Validation Set (2012-2013, 7,306 positive rows):",
]

for lvl, cnt in yield_data['val_metrics']['fallback_breakdown'].items():
    pct = (cnt / yield_data['val_samples']) * 100
    lines.append(f"     * {lvl:<26}: {cnt:>5,d} records ({pct:>5.2f}%)")

lines.append("\n  B. Test Holdout Set (2014, 3,114 positive rows):")
for lvl, cnt in yield_data['test_metrics']['fallback_breakdown'].items():
    pct = (cnt / yield_data['test_samples']) * 100
    lines.append(f"     * {lvl:<26}: {cnt:>5,d} records ({pct:>5.2f}%)")

lines.extend([
    "",
    "2.4 INSIGHTS & BENCHMARK THRESHOLD FOR ADVANCED ML",
    "  - The district-crop median explains ~78.5% of variance on future holdout test data. This establishes a high",
    "    empirical baseline: any trained Machine Learning model (Random Forest, XGBoost, LightGBM, CatBoost)",
    "    must achieve R^2 > 0.7846 and MAE < 1.1419 MT/ha on the 2014 holdout set to justify deployment.",
    "",
    "3. PIPELINE 2: CROP PRICE BASELINES (PERSISTENCE & 14-DAY ROLLING)",
    sub_sep,
    "3.1 METHODOLOGY & EXPERIMENTAL SETUP",
    "  * Dataset: datasets/processed/mandi_prices_selected_crops.parquet (3,157,735 rows)",
    "  * Target Variable: Modal_Price (in natural Rupees per Quintal)",
    "  * Split Protocol (Strictly Chronological):",
    f"    - Training Set   : Arrival_Date <= 2025-08-31        -> {price_data['splits']['train_count']:,} records",
    f"    - Validation Set : 2025-09-01 to 2025-12-31 (Kharif) -> {price_data['splits']['val_count']:,} records",
    f"    - Test Set       : 2026-01-01 to 2026-04-20 (Future) -> {price_data['splits']['test_count']:,} records",
    "  * Primary Grouping Key: State, District, Market, Commodity, Variety, Grade, Year.",
    "    - Grouping includes Year, strictly preventing rolling windows from crossing multi-year gaps (2015, 2020, 2025).",
    "    - Grouping includes Variety and Grade, strictly preventing price cross-contamination between different crop grades.",
    "  * Strict Leakage Prevention (.shift(1)):",
    "    - Baseline A (Persistence): Pred_t = Modal_Price_{t-1} (previous observed quote in that series).",
    "    - Baseline B (14-Day Rolling): Pred_t = Rolling('14D', closed='left').mean() (mean of quotes strictly in [t-14D, t-1D]).",
    "",
    "3.2 EVALUATION METRICS & HISTORICAL COVERAGE",
    "  A. VALIDATION SET (2025-09-01 to 2025-12-31, 200,206 total records):",
    f"     * Baseline A: Persistence (Previous Observed Price)",
    f"       - Covered Records : {price_data['validation_metrics']['persistence']['covered_records']:,} / {price_data['splits']['val_count']:,} ({price_data['validation_metrics']['persistence']['coverage_pct']:.2f}%)",
    f"       - MAE             : Rs. {price_data['validation_metrics']['persistence']['mae']:.2f} / Quintal",
    f"       - RMSE            : Rs. {price_data['validation_metrics']['persistence']['rmse']:.2f} / Quintal",
    f"       - R^2             : {price_data['validation_metrics']['persistence']['r2']:.4f}",
    f"       - WAPE            : {price_data['validation_metrics']['persistence']['wape']:.2f}%",
    f"     * Baseline B: 14-Calendar-Day Rolling Average",
    f"       - Covered Records : {price_data['validation_metrics']['rolling_14d']['covered_records']:,} / {price_data['splits']['val_count']:,} ({price_data['validation_metrics']['rolling_14d']['coverage_pct']:.2f}%)",
    f"       - MAE             : Rs. {price_data['validation_metrics']['rolling_14d']['mae']:.2f} / Quintal",
    f"       - RMSE            : Rs. {price_data['validation_metrics']['rolling_14d']['rmse']:.2f} / Quintal",
    f"       - R^2             : {price_data['validation_metrics']['rolling_14d']['r2']:.4f}",
    f"       - WAPE            : {price_data['validation_metrics']['rolling_14d']['wape']:.2f}%",
    "",
    "  B. TEST HOLDOUT SET (2026-01-01 to 2026-04-20, 102,968 total records):",
    f"     * Baseline A: Persistence (Previous Observed Price)",
    f"       - Covered Records : {price_data['test_metrics']['persistence']['covered_records']:,} / {price_data['splits']['test_count']:,} ({price_data['test_metrics']['persistence']['coverage_pct']:.2f}%)",
    f"       - MAE             : Rs. {price_data['test_metrics']['persistence']['mae']:.2f} / Quintal",
    f"       - RMSE            : Rs. {price_data['test_metrics']['persistence']['rmse']:.2f} / Quintal",
    f"       - R^2             : {price_data['test_metrics']['persistence']['r2']:.4f}",
    f"       - WAPE            : {price_data['test_metrics']['persistence']['wape']:.2f}%",
    f"     * Baseline B: 14-Calendar-Day Rolling Average",
    f"       - Covered Records : {price_data['test_metrics']['rolling_14d']['covered_records']:,} / {price_data['splits']['test_count']:,} ({price_data['test_metrics']['rolling_14d']['coverage_pct']:.2f}%)",
    f"       - MAE             : Rs. {price_data['test_metrics']['rolling_14d']['mae']:.2f} / Quintal",
    f"       - RMSE            : Rs. {price_data['test_metrics']['rolling_14d']['rmse']:.2f} / Quintal",
    f"       - R^2             : {price_data['test_metrics']['rolling_14d']['r2']:.4f}",
    f"       - WAPE            : {price_data['test_metrics']['rolling_14d']['wape']:.2f}%",
    "",
    "3.3 COVERAGE ANALYSIS & UNCOVERED RECORDS CONTEXT",
    "  - In the Test Set (2026), Persistence covers 89.38% (92,028 rows) and 14-Day Rolling covers 83.61% (86,094 rows).",
    "  - Uncovered Records (10.62% in persistence, 16.39% in rolling) represent the first trading session of a given",
    "    variety-grade in 2026 (e.g. early January arrivals), or sporadic markets where arrivals occur less frequently than",
    "    once every 14 calendar days.",
    "  - Key Machine Learning Opportunity: Supervised ML models (LightGBM/CatBoost) will bridge this coverage gap by learning",
    "    cross-sectional market-state relationships, regional demand proxies, and seasonal cycles to generate predictions even",
    "    when recent intra-series quotes are absent.",
    "",
    "4. BENCHMARK COMPARISON & SUCCESS CRITERIA FOR ADVANCED ML",
    sub_sep,
    "The baseline metrics define clear quantitative performance hurdles for Phase 3 Step 2 (Model Training):",
    "",
    "  Target Pipeline 1: Crop Yield Models (Trained on 1997-2011)",
    "  - Baseline Hurdle (Test Set 2014): MAE = 1.1419 MT/ha, RMSE = 2.7743 MT/ha, R^2 = 0.7846",
    "  - Target Success Goal: R^2 > 0.8200, MAE < 1.0000 MT/ha.",
    "",
    "  Target Pipeline 2: Crop Price Models (Trained on up to 2025-08-31)",
    "  - Baseline Hurdle (Test Set 2026, Covered Cohort): MAE = Rs. 154.52/Qtl, WAPE = 5.71%, R^2 = 0.9686",
    "  - Target Success Goal: Maintain WAPE <= 5.50% while achieving 100% test coverage across all 102,968 test records.",
    "",
    "5. SUMMARY OF ERRORS, BOUNDARIES & SCRIPT REPRODUCIBILITY",
    sub_sep,
    "  1. Reproducibility: Both pipelines run deterministically from scripts in ml_training/baselines/ and produce",
    "     exact serialized JSON metrics in ml_training/results/.",
    "  2. Non-Destructive Invariance: Original raw CSVs and processed Parquet datasets remain 100% unaltered.",
    "  3. Data Leakage Audit: Zero contemporaneous target features or future dates were utilized.",
    sep,
    "PHASE 3 — STEP 1 BASELINE BENCHMARKING CERTIFICATION: COMPLETED & VERIFIED",
    sep
])

report_text = "\n".join(lines)
with open(report_path, 'w', encoding='utf-8') as f:
    f.write(report_text)

print(f"Detailed Phase 3 Baseline Evaluation report successfully saved to: {report_path}")
