# FarmSathi Pro 🌿

**AI-Powered Agricultural Intelligence Platform**

FarmSathi Pro is an end-to-end agricultural decision-support platform built with Python, Streamlit, XGBoost, LightGBM, Plotly, and SQLite. It provides farmers, researchers, and agronomists with crop yield estimation, single-date wholesale APMC mandi price forecasting, historical market analytics, multi-model performance evaluation, persistent prediction history, and structured CSV reporting.

---

## 1. Project Overview

FarmSathi Pro integrates processed Indian agricultural datasets, trained gradient-boosted regression models, and a 8-page Streamlit web interface backed by clean Python service modules:

1. **Dashboard** — Live KPI summary from SQLite prediction history, observed Crop Yield & Agmarknet market summaries, recent prediction activity feed, and submission timeline.
2. **Crop Yield Prediction** — Regional yield (`MT/ha`) and gross farm production (`MT = Yield × Cultivated Area`) inference using the trained **XGBoost Regressor**, separating district historical macro-acreage from personal farm area.
3. **Crop Price Prediction** — Single-date wholesale mandi modal price (`₹/quintal`) forecasting using the trained **LightGBM Regressor** with APMC suffix normalization, optional user Lag-1 quote input, and training-derived District–Season–Commodity cold-start fallback medians.
4. **Market Insights** — Interactive historical Agmarknet exploration (`3,157,735` records across 9 approved commodities, 33 states, and 2015 / 2020 / 2025 / partial 2026) with cascading State/District/Mandi filters.
5. **Model Analytics** — Transparent Phase 3 evaluation across 6 regression algorithms per pipeline (`Ridge`, `Decision Tree`, `Random Forest`, `XGBoost`, `LightGBM`, `CatBoost`), strictly separating validation metrics from holdout test metrics and full-test vs. common-subset comparisons.
6. **Prediction History** — Persistent SQLite prediction log with type/crop/date/text filtering and formula-sanitized CSV exports.
7. **Reports & Downloads** — Five verified CSV report exports backed by SQLite history, Phase 3 JSON evaluation benchmarks, and processed Agmarknet summaries.
8. **About Project** — Architecture overview, methodology pipeline, algorithm breakdown, and dataset documentation.

---

## 2. Problem Statement

Small and marginal farmers face two major decision risks: uncertain pre-harvest crop productivity and volatile wholesale APMC mandi prices. Lack of accessible decision tools connecting district historical crop productivity and regulated market price behavior leads to sub-optimal crop planning, distressed post-harvest sales, and limited market price visibility.

---

## 3. Project Objectives

- Predict regional agricultural crop yield (`MT/ha`) and gross farm harvest (`MT`) across **9 approved core crops** (`Rice`, `Wheat`, `Maize`, `Cotton(lint)`, `Soyabean`, `Arhar/Tur`, `Potato`, `Onion`, `Tomato`).
- Forecast single-date wholesale mandi modal prices (`₹/quintal`) using strictly prior lag information (`Has_Lag_1`) and native missing-value / District–Season–Commodity fallback handling without future data leakage.
- Enable transparent historical market exploration across observed Agmarknet periods without fabricating arrival volumes or zero-filling unobserved date gaps.
- Benchmark 6 regression architectures (`Ridge`, `Decision Tree`, `Random Forest`, `XGBoost`, `LightGBM`, `CatBoost`) using reproducible temporal holdout splits.
- Persist predictions in SQLite with idempotent deduplication, HTML/CSV injection safeguards, and SHA-256 model integrity checks before deserialization.

---

## 4. Key Features

- **Leakage-Free Dual ML Inference**: XGBoost for Yield and LightGBM for single-date Price, verified against `model_artifact_hashes.json` (SHA-256) prior to loading.
- **APMC Market Normalization**: Strips trailing `APMC` suffixes consistently (`Lasalgaon APMC` → `Lasalgaon`) across price inference and market analytics.
- **Persistent SQLite Store (`services/history_service.py`)**: Parameterized SQL queries, schema `CHECK` constraints, idempotent rerun/callback deduplication, and sanitized error handling.
- **Security Hardening**: `html.escape()` across dynamic/DB-backed HTML templates, CSV formula neutralization (`sanitize_csv_cell()`), bounded custom input lengths (`<= 100` chars), path-redacted UI errors with local logging (`logs/farmsathi.log`), and gated test-mode overrides (`FARMSATHI_TEST_MODE`).

---

## 5. Technology Stack

| Layer | Technologies |
|---|---|
| Frontend & Reactive UI | Python 3.12 / 3.13, Streamlit (`>=1.35.0,<2.0.0`), Modular CSS3, Client JS |
| Data & Columnar I/O | Pandas (`>=2.0.0,<4.0.0`), NumPy (`>=1.26.0,<3.0.0`), PyArrow (`>=14.0.0,<27.0.0`) |
| Production ML Inference | XGBoost (`>=2.0.0,<4.0.0`), LightGBM (`>=4.0.0,<5.0.0`), Scikit-learn, Joblib |
| Visualization | Plotly Express & Plotly Graph Objects (`>=5.20.0,<8.0.0`) |
| Persistence | SQLite (`data/prediction_history.db`) |
| Training / Security Audit (Dev Only) | CatBoost, psutil, `pip-audit` (`requirements-dev.txt`) |

---

## 6. System Architecture

```
Streamlit UI (app.py + pages/p1..p8)
   ├── Reusable Components (components/sidebar.py, header.py, cards.py, charts.py)
   ├── Helpers & Sanitization (utils/helpers.py, formatting.py)
   └── Service Layer (services/)
        ├── prediction_engine.py  ──▶ ml_training/saved_models/ (XGBoost, LightGBM, SHA-256 manifest, encoders, lookup Parquets)
        ├── history_service.py    ──▶ data/prediction_history.db (SQLite)
        ├── dashboard_service.py  ──▶ SQLite + datasets/processed/*.parquet + ml_training/results/*.json
        └── market_service.py     ──▶ datasets/processed/mandi_prices_selected_crops.parquet (cached column projection)
```

---

## 7. Project Directory Structure

```
FarmSathi-Pro/
├── app.py                              # Main Streamlit entry point & 8-page router
├── requirements.txt                    # Bounded runtime dependencies (-c constraints.txt)
├── constraints.txt                     # Pinned runtime dependency versions
├── requirements-dev.txt                # Training & security-audit dependencies
├── constraints-dev.txt                 # Pinned dev/training/audit versions
├── packages.txt                        # Debian system package (libgomp1 for LightGBM/XGBoost)
├── .gitattributes                      # Git LFS pointer rules (crop_price_train.parquet)
├── .gitignore                          # Excludes DBs, secrets, caches, raw data & unused models
├── .streamlit/config.toml              # Production theme, client & CORS/XSRF configuration
├── assets/                             # Modular CSS stylesheets & client JS
├── components/                         # Sidebar, header, escaped cards & Plotly charts
├── pages/                              # p1_dashboard .. p8_about (8 pages)
├── services/                           # prediction_engine, history_service, dashboard_service, market_service
├── utils/                              # Logging, test-override guard, HTML/CSV sanitization, formatting
├── datasets/
│   ├── processed/                      # crop_yield_cleaned.parquet & mandi_prices_selected_crops.parquet
│   └── reports/                        # Audit, evaluation & deployment reports
├── ml_training/
│   ├── features/                       # Pipeline JSON configs & crop_price_train.parquet (Git LFS)
│   ├── results/                        # Authoritative Phase 3 evaluation & audit JSONs
│   └── saved_models/                   # Production .joblib models, SHA-256 manifest, encoders & baselines
└── scripts/                            # Automated Phase 4 & Phase 5 verification suites
```

---

## 8. Machine Learning Algorithms & Evaluation Methodology

All 6 regression algorithms (`Ridge Regression`, `Decision Tree Regressor`, `Random Forest Regressor`, `XGBoost Regressor`, `LightGBM Regressor`, `CatBoost Regressor`) were evaluated using temporal splits with zero future target leakage:

| Pipeline | Split Strategy | Selected Production Model | Holdout Test Metrics |
|---|---|---|---|
| **Crop Yield (`MT/ha`)** | Train `1997–2011` (`55,216`) · Val `2012–2013` (`7,306`) · Test `2014` (`3,114`, positive yield) | **XGBoost Regressor** (`yield_xgboost_regressor.joblib`) | Test MAE `1.1270` · Test RMSE `2.7472` · Test R² `0.7888` · Test WAPE `26.02%` |
| **Crop Price (`₹/quintal`)** | Train `≤ Aug 2025` (`2,854,561`) · Val `Sep–Dec 2025` (`200,206`) · Full Test `Jan–Apr 2026` (`102,968`) | **LightGBM Regressor** (`price_lightgbm_regressor.joblib`) | Full Test MAE `₹229.51` · Test RMSE `₹513.11` · Test R² `0.9258` · Test WAPE `8.43%` |

- **Fair Comparison Rule**: R² represents proportion of target variance explained (not percentage accuracy). Full-test ML metrics (`102,968` rows) are separated from the `92,028`-row common Lag-1 subset benchmark.
- **Candidate Selection Rationale**: XGBoost achieved the lowest Crop Yield Test & Validation MAE without validation outlier instability; LightGBM ranked #1 on Known Markets (`MAE ₹299.25/qtl`) with native missing-lag handling and rapid training (`45.38s` vs Random Forest's `311.42s`).

---

## 9. Dataset Sources and Attribution

- **Crop Yield Statistics**: Processed district-wise, season-wise historical crop production statistics (`datasets/processed/crop_yield_cleaned.parquet`, `1997–2014`, `65,636` positive-yield rows across 9 approved crops; 230 historical zero-yield cases isolated cleanly).
- **Agmarknet Wholesale Mandi Prices**: Processed daily wholesale APMC market observations (`datasets/processed/mandi_prices_selected_crops.parquet`, `3,157,735` records spanning `2015`, `2020`, `2025`, and partial `2026` from `2026-01-01` through `2026-04-20` across 33 states/UTs and 9 approved commodities).

---

## 10. Installation Instructions (Local)

```bash
# 1. Clone repository with Git LFS
git lfs install
git clone https://github.com/UdayKumbhar532/FarmSathi-Pro.git
cd FarmSathi-Pro
git lfs pull

# 2. Create and activate an isolated virtual environment (Python 3.12 or 3.13)
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

# 3. Install pinned runtime dependencies
pip install -r requirements.txt -c constraints.txt
```

For optional training/benchmarking and CVE audit tooling:

```bash
pip install -r requirements-dev.txt -c constraints-dev.txt
```

---

## 11. Local Execution Instructions

```bash
streamlit run app.py
```

The application opens at `http://localhost:8501`.

Run the verification suites (with explicit isolated test mode enabled):

```bash
# Windows PowerShell:
$env:FARMSATHI_TEST_MODE="1"
python scripts/test_phase4_final_e2e.py
python scripts/test_phase5_high_security.py
python scripts/test_phase5_medium_remediation.py
python scripts/test_phase5_low_remediation.py
```

---

## 12. Streamlit Community Cloud Deployment Instructions

1. Push the repository (including `.gitattributes` and Git LFS objects for `ml_training/features/crop_price_train.parquet`) to GitHub (`UdayKumbhar532/FarmSathi-Pro`, branch `main`).
2. Visit [https://share.streamlit.io/](https://share.streamlit.io/) and sign in with GitHub.
3. Click **Create app** → select repository `UdayKumbhar532/FarmSathi-Pro`, branch `main`, and main file path `app.py`.
4. Under **Advanced settings**, choose **Python 3.12** or **Python 3.13** (Streamlit Cloud reads `packages.txt` for `libgomp1` and `requirements.txt` with `-c constraints.txt`).
5. Leave `FARMSATHI_TEST_MODE` unset in production and deploy.

---

## 13. Known Limitations

- **Ephemeral Cloud Storage for SQLite**: On Streamlit Community Cloud, `data/prediction_history.db` resides on an ephemeral container filesystem. Predictions saved during an active container session persist across page navigation and script reruns, **but are not permanently guaranteed across container restarts, sleeps, or redeployments** without connecting an external database.
- **Non-Contiguous Agmarknet Years & Partial 2026 Scope**: Observed mandi data spans `2015`, `2020`, `2025`, and `2026-01-01..2026-04-20` (`8` of `9` crops appear in `2026`; `Rice` / `Paddy (Dhan)(Common)` appears in `2015, 2020, 2025` only). Gap years are never zero-filled or interpolated.
- **No Physical Arrival Volume Column**: Agmarknet Parquet datasets contain price quotes without physical arrival tonnage (`Quintals`/`Tonnes`); reporting charts count price observations and distinct active mandis only.
- **Yield Advisory Fields & Summary DB Scope**: Soil, irrigation, fertilizer, rainfall, and temperature fields on the Yield page serve as displayed farm advisory context and do not alter XGBoost inference weights; SQLite history stores predicted yield (`MT/ha`) without cultivated farm area (`ha`).
- **Memory Footprint**: Loading both multi-million-row price Parquets simultaneously uses ~`1.57 GB` RSS; Streamlit Cloud containers provide up to ~`2.7 GB` RAM.

---

## 14. Future Enhancements

- External persistent database backend (e.g., PostgreSQL / Supabase / Turso) for durable cloud-hosted prediction history across redeployments.
- Compact pre-computed Price UI metadata file (`<1 MB`) to replace runtime loading of the `61.41 MB` `crop_price_train.parquet` table.
- Native JSON/UBJ/text model serialization in addition to SHA-256 manifest verification.
- Multilingual interface localization (Hindi, Telugu, Marathi) and real-time meteorological/mandi API feeds.
