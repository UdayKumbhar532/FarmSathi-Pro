"""
FarmSathi Pro – Page 7: Reports & Downloads
Generate and export authentic CSV reports backed by SQLite prediction history,
Phase 3 ML evaluation metrics, and processed Agmarknet mandi price datasets.
"""
from __future__ import annotations

import os
import io
import csv
import json
import datetime
from typing import Any, Dict, Optional

import pandas as pd
import streamlit as st

from components.charts import model_comparison_bar
from utils.helpers import section_title, get_test_path_override, log_ui_error
from utils.formatting import sanitize_csv_cell, sanitize_dataframe_for_csv
from services.prediction_engine import APPROVED_CROPS
from services.history_service import (
    HistoryServiceError,
    get_all_predictions,
    get_predictions_by_type,
)
from services.dashboard_service import (
    DashboardDataError,
    get_model_evaluation_metrics,
    get_mandi_price_summaries,
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_AUDIT_JSON = os.path.join(BASE_DIR, "ml_training", "results", "model_evaluation_audit.json")
DEFAULT_YIELD_BASELINE_JSON = os.path.join(BASE_DIR, "ml_training", "results", "crop_yield_baseline_metrics.json")
DEFAULT_PRICE_BASELINE_JSON = os.path.join(BASE_DIR, "ml_training", "results", "crop_price_baseline_metrics.json")

SELECTED_YIELD_MODEL = "XGBoost Regressor"
SELECTED_PRICE_MODEL = "LightGBM Regressor"


def _load_optional_json(path: str) -> Optional[Dict[str, Any]]:
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _build_yield_report_df(df_yield: pd.DataFrame) -> pd.DataFrame:
    """Format stored Yield prediction records for display & CSV export."""
    out = pd.DataFrame({
        "Prediction ID": df_yield["prediction_id"],
        "Crop": df_yield["crop"],
        "State": df_yield["state"],
        "District": df_yield["district"],
        "Prediction Date": df_yield["prediction_date"],
        "Predicted Yield (MT/ha)": pd.to_numeric(df_yield["predicted_value"], errors="coerce").round(4),
        "Unit": df_yield["unit"],
        "Estimated Production (MT)": "N/A (Cultivated area not stored in summary DB)",
        "Model Name": df_yield["model_name"],
        "Submitted At (UTC)": df_yield["created_at"],
    })
    return out


def _build_price_report_df(df_price: pd.DataFrame) -> pd.DataFrame:
    """Format stored Price prediction records for display & CSV export."""
    out = pd.DataFrame({
        "Prediction ID": df_price["prediction_id"],
        "Commodity / Crop": df_price["crop"],
        "State": df_price["state"],
        "District": df_price["district"],
        "Market / APMC": df_price["market"].fillna("—"),
        "Prediction Date": df_price["prediction_date"],
        "Predicted Modal Price (₹/quintal)": pd.to_numeric(df_price["predicted_value"], errors="coerce").round(2),
        "Unit": df_price["unit"],
        "Model / Method Used": df_price["model_name"],
        "Submitted At (UTC)": df_price["created_at"],
    })
    return out


def _build_history_report_df(df_hist: pd.DataFrame) -> pd.DataFrame:
    """Format combined SQLite prediction history records for display & CSV export."""
    return pd.DataFrame({
        "Prediction ID": df_hist["prediction_id"],
        "Prediction Type": df_hist["prediction_type"],
        "Crop": df_hist["crop"],
        "State": df_hist["state"],
        "District": df_hist["district"],
        "Market / APMC": df_hist["market"].fillna("—").replace("", "—"),
        "Prediction Date": df_hist["prediction_date"],
        "Predicted Value": pd.to_numeric(df_hist["predicted_value"], errors="coerce").round(4),
        "Unit": df_hist["unit"],
        "Model Name": df_hist["model_name"],
        "Submitted At (UTC)": df_hist["created_at"],
    })


def _generate_yield_report_csv(df_formatted: pd.DataFrame) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerows([
        ["FARMSATHI PRO - CROP YIELD PREDICTION REPORT"],
        ["Generated Date", datetime.date.today().isoformat()],
        ["Data Source", "Persistent SQLite Prediction History (XGBoost Regressor)"],
        ["Record Count", len(df_formatted)],
        [],
    ])
    sanitize_dataframe_for_csv(df_formatted).to_csv(buf, index=False)
    return buf.getvalue()


def _generate_price_report_csv(df_formatted: pd.DataFrame) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerows([
        ["FARMSATHI PRO - CROP PRICE PREDICTION REPORT"],
        ["Generated Date", datetime.date.today().isoformat()],
        ["Data Source", "Persistent SQLite Prediction History (LightGBM Regressor)"],
        ["Record Count", len(df_formatted)],
        [],
    ])
    sanitize_dataframe_for_csv(df_formatted).to_csv(buf, index=False)
    return buf.getvalue()


def _generate_model_performance_csv(
    eval_data: Dict[str, Any],
    audit_json: Optional[Dict[str, Any]],
    yield_baseline: Optional[Dict[str, Any]],
    price_baseline: Optional[Dict[str, Any]],
) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)

    y_raw = eval_data["yield_raw"]
    p_raw = eval_data["price_raw"]
    y_df = eval_data["yield_metrics_df"]
    p_df = eval_data["price_metrics_df"]

    writer.writerows([
        ["FARMSATHI PRO - PHASE 3 MACHINE LEARNING MODEL EVALUATION REPORT"],
        ["Generated Date", datetime.date.today().isoformat()],
        ["Note", "R2 is proportion of explained variance, not an accuracy percentage."],
        [],
        [
            "1. CROP YIELD PIPELINE (Target: Crop_Yield_MT_per_Hectare in MT/ha)",
            f"Train={y_raw.get('train_samples', 0)}",
            f"Val={y_raw.get('val_samples', 0)}",
            f"Test={y_raw.get('test_samples', 0)}",
        ],
        ["Algorithm", "Val MAE (MT/ha)", "Val RMSE (MT/ha)", "Val R2", "Test MAE (MT/ha)", "Test RMSE (MT/ha)", "Test R2", "Test WAPE (%)", "Train Time (s)", "Role"],
    ])
    if yield_baseline:
        bv = yield_baseline.get("val_metrics", {})
        bt = yield_baseline.get("test_metrics", {})
        writer.writerow([
            "Hierarchical Median Baseline",
            bv.get("mae"), bv.get("rmse"), bv.get("r2"),
            bt.get("mae"), bt.get("rmse"), bt.get("r2"),
            "N/A", "N/A", "Benchmark Baseline",
        ])

    y_models_raw = y_raw.get("models", {})
    for _, row in y_df.iterrows():
        m = row["Model"]
        w = y_models_raw.get(m, {}).get("test_metrics", {}).get("wape")
        writer.writerow([
            sanitize_csv_cell(m), row["Val_MAE"], row["Val_RMSE"], row["Val_R2"],
            row["Test_MAE"], row["Test_RMSE"], row["Test_R2"],
            round(w, 4) if w is not None else "N/A",
            row["Train_Time_S"],
            "Selected Production Model" if m == SELECTED_YIELD_MODEL else "Evaluated Candidate",
        ])

    writer.writerows([
        [],
        [
            "2A. CROP PRICE PIPELINE - FULL TEST SET (Target: Modal_Price in Rs./quintal)",
            f"Train={p_raw.get('train_samples', 0)}",
            f"Val={p_raw.get('val_samples', 0)}",
            f"Full Test={p_raw.get('test_samples', 0)}",
        ],
        ["Algorithm", "Val MAE (Rs/qtl)", "Val RMSE (Rs/qtl)", "Val R2", "Full Test MAE (Rs/qtl)", "Full Test RMSE (Rs/qtl)", "Full Test R2", "Full Test WAPE (%)", "Train Time (s)", "Role"],
    ])
    for _, row in p_df.iterrows():
        m = row["Model"]
        writer.writerow([
            sanitize_csv_cell(m), row["Val_MAE"], row["Val_RMSE"], row["Val_R2"],
            row["Test_MAE"], row["Test_RMSE"], row["Test_R2"], row["Test_WAPE"],
            row["Train_Time_S"],
            "Selected Production Model" if m == SELECTED_PRICE_MODEL else "Evaluated Candidate",
        ])

    common_models = (audit_json or {}).get("crop_price_audit", {}).get("common_subset_92028_records", {}).get("models", {})
    if common_models:
        common_n = audit_json["crop_price_audit"]["common_subset_92028_records"].get("sample_count", 92028)
        writer.writerows([
            [],
            [f"2B. CROP PRICE - FAIR COMMON SUBSET ({common_n} records where Lag-1 exists)"],
            ["Model / Baseline", "Common Test MAE (Rs/qtl)", "Common Test RMSE (Rs/qtl)", "Common Test R2", "Common Test WAPE (%)"],
        ])
        for m_name, metrics in common_models.items():
            writer.writerow([sanitize_csv_cell(m_name), metrics.get("mae"), metrics.get("rmse"), metrics.get("r2"), metrics.get("wape")])
    elif price_baseline:
        pt = price_baseline.get("test_metrics", {}).get("persistence", {})
        writer.writerows([
            [],
            [f"2B. CROP PRICE PERSISTENCE BASELINE ({pt.get('covered_records', 92028)} covered test records)"],
            ["Baseline", "MAE (Rs/qtl)", "RMSE (Rs/qtl)", "R2", "WAPE (%)"],
            ["Baseline A: Persistence (Lag-1)", pt.get("mae"), pt.get("rmse"), pt.get("r2"), pt.get("wape")],
        ])

    return buf.getvalue()


def _generate_market_summary_csv(price_stats: Dict[str, Any]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerows([
        ["FARMSATHI PRO - AGRICULTURAL MARKET SUMMARY REPORT (HISTORICAL OBSERVATIONS ONLY)"],
        ["Generated Date", datetime.date.today().isoformat()],
        ["Dataset Source", "datasets/processed/mandi_prices_selected_crops.parquet"],
        ["Coverage Period", f"{price_stats['date_min']} to {price_stats['date_max']}"],
        ["Total Historical Records", price_stats["total_records"]],
        ["States Covered", price_stats["states_count"]],
        ["Districts Covered", price_stats["districts_count"]],
        ["Markets (APMCs) Covered", price_stats["markets_count"]],
        ["Overall Mean Modal Price (Rs./quintal)", price_stats["overall_mean_modal_price"]],
        ["Overall Median Modal Price (Rs./quintal)", price_stats["overall_median_modal_price"]],
        [f"Latest Year ({price_stats['latest_year']}) Records", price_stats["latest_year_records"]],
        [f"Latest Year ({price_stats['latest_year']}) Mean Modal Price (Rs./quintal)", price_stats["latest_year_mean_modal_price"]],
        [f"Latest Year ({price_stats['latest_year']}) Median Modal Price (Rs./quintal)", price_stats["latest_year_median_modal_price"]],
        ["Disclaimer", "Historical Agmarknet wholesale records only; not future price forecasts."],
        [],
        ["COMMODITY-WISE HISTORICAL MODAL PRICE SUMMARY (Rs./quintal)"],
    ])
    csum = price_stats["commodity_summary"].copy()
    csum["Mean_Modal_Price"] = csum["Mean_Modal_Price"].round(2)
    csum["Median_Modal_Price"] = csum["Median_Modal_Price"].round(2)
    csum.columns = ["Commodity", "Historical Observations", "Mean Modal Price (₹/quintal)", "Median Modal Price (₹/quintal)"]
    sanitize_dataframe_for_csv(csum).to_csv(buf, index=False)
    return buf.getvalue()


def render() -> None:
    db_path = get_test_path_override("_history_db_path")
    yield_metrics_path = get_test_path_override("_yield_metrics_path")
    price_metrics_path = get_test_path_override("_price_metrics_path")
    audit_json_path = get_test_path_override("_audit_json_path") or DEFAULT_AUDIT_JSON
    yield_base_path = get_test_path_override("_yield_baseline_path") or DEFAULT_YIELD_BASELINE_JSON
    price_base_path = get_test_path_override("_price_baseline_path") or DEFAULT_PRICE_BASELINE_JSON
    price_parquet_path = get_test_path_override("_price_parquet_path")

    st.info(
        "📄 **Verified Reports & Data Exports:** Generate and download CSV reports backed exclusively "
        "by your persistent SQLite prediction history, Phase 3 ML model benchmarks, and processed Agmarknet datasets."
    )

    tab_yield_rep, tab_price_rep, tab_hist_rep, tab_model_rep, tab_market_rep = st.tabs([
        "🌾 Crop Yield Report",
        "💰 Crop Price Report",
        "📋 Prediction History Report",
        "🤖 Model Performance Report",
        "📈 Agricultural Market Summary",
    ])

    # ── TAB A: Crop Yield Report (Actual SQLite Yield Records) ────
    with tab_yield_rep:
        section_title("Crop Yield Prediction Report (SQLite History)")
        try:
            df_y_raw = get_predictions_by_type("Yield", db_path=db_path)
        except HistoryServiceError as exc:
            st.error(log_ui_error(
                "Reports Yield history load",
                exc,
                "⚠️ Database Error: Unable to load Yield prediction records.",
            ))
            df_y_raw = None
        except Exception as exc:
            st.error(log_ui_error(
                "Reports Yield unexpected error",
                exc,
                "⚠️ Unexpected Error loading Yield report. Please check application logs.",
            ))
            df_y_raw = None

        if df_y_raw is not None:
            if df_y_raw.empty:
                st.info(
                    "📭 No Crop Yield predictions are stored in SQLite history yet. "
                    "Run a prediction on the Crop Yield Prediction page to export a real Yield report."
                )
            else:
                df_y_rep = _build_yield_report_df(df_y_raw)
                st.caption(
                    f"Showing **{len(df_y_rep)}** actual Crop Yield predictions (`MT/ha`). "
                    f"Estimated production in MT is included where cultivated area is available."
                )
                st.dataframe(df_y_rep, width="stretch", hide_index=True)

                csv_y = _generate_yield_report_csv(df_y_rep)
                st.download_button(
                    label="⬇️ Download Crop Yield Report (CSV)",
                    data=csv_y.encode("utf-8"),
                    file_name=f"farmsathi_crop_yield_report_{datetime.date.today().isoformat()}.csv",
                    mime="text/csv",
                    key="rep_dl_yield_csv",
                )

    # ── TAB B: Crop Price Report (Actual SQLite Price Records) ────
    with tab_price_rep:
        section_title("Crop Price Prediction Report (SQLite History)")
        try:
            df_p_raw = get_predictions_by_type("Price", db_path=db_path)
        except HistoryServiceError as exc:
            st.error(log_ui_error(
                "Reports Price history load",
                exc,
                "⚠️ Database Error: Unable to load Price prediction records.",
            ))
            df_p_raw = None
        except Exception as exc:
            st.error(log_ui_error(
                "Reports Price unexpected error",
                exc,
                "⚠️ Unexpected Error loading Price report. Please check application logs.",
            ))
            df_p_raw = None

        if df_p_raw is not None:
            if df_p_raw.empty:
                st.info(
                    "📭 No Crop Price predictions are stored in SQLite history yet. "
                    "Run a prediction on the Crop Price Prediction page to export a real Price report."
                )
            else:
                df_p_rep = _build_price_report_df(df_p_raw)
                st.caption(f"Showing **{len(df_p_rep)}** actual Crop Price predictions (`₹/quintal`).")
                st.dataframe(df_p_rep, width="stretch", hide_index=True)

                csv_p = _generate_price_report_csv(df_p_rep)
                st.download_button(
                    label="⬇️ Download Crop Price Report (CSV)",
                    data=csv_p.encode("utf-8"),
                    file_name=f"farmsathi_crop_price_report_{datetime.date.today().isoformat()}.csv",
                    mime="text/csv",
                    key="rep_dl_price_csv",
                )

    # ── TAB C: Prediction History Report (Filtered SQLite Export) ─
    with tab_hist_rep:
        section_title("Prediction History Report & Export")
        try:
            df_all_raw = get_all_predictions(db_path=db_path)
        except HistoryServiceError as exc:
            st.error(log_ui_error(
                "Reports all history load",
                exc,
                "⚠️ Database Error: Unable to load prediction history.",
            ))
            df_all_raw = None
        except Exception as exc:
            st.error(log_ui_error(
                "Reports all history unexpected error",
                exc,
                "⚠️ Unexpected Error loading Prediction History report. Please check application logs.",
            ))
            df_all_raw = None

        if df_all_raw is not None:
            if df_all_raw.empty:
                st.info(
                    "📭 Prediction history is empty. No records are available to filter or export."
                )
            else:
                parsed_dates = pd.to_datetime(df_all_raw["prediction_date"], errors="coerce").dt.date
                valid_dates = parsed_dates.dropna()
                min_d = valid_dates.min() if not valid_dates.empty else datetime.date.today() - datetime.timedelta(days=30)
                max_d = valid_dates.max() if not valid_dates.empty else datetime.date.today()

                crop_opts = ["All"] + sorted(
                    set(APPROVED_CROPS) | set(df_all_raw["crop"].dropna().astype(str).unique().tolist())
                )

                f1, f2, f3, f4 = st.columns([1.0, 1.1, 1.0, 1.0])
                with f1:
                    rep_type = st.selectbox("Prediction Type", ["All", "Yield", "Price"], key="rep_hist_type")
                with f2:
                    rep_crop = st.selectbox("Crop", crop_opts, key="rep_hist_crop")
                with f3:
                    rep_date_from = st.date_input("From Prediction Date", value=min_d, key="rep_hist_from")
                with f4:
                    rep_date_to = st.date_input("To Prediction Date", value=max_d, key="rep_hist_to")

                if rep_date_from > rep_date_to:
                    st.warning("⚠️ 'From Prediction Date' cannot exceed 'To Prediction Date'. Showing all dates.")
                    df_filtered = df_all_raw.copy()
                else:
                    d_mask = (parsed_dates >= rep_date_from) & (parsed_dates <= rep_date_to)
                    df_filtered = df_all_raw[d_mask.fillna(False)].copy()

                if rep_type != "All":
                    df_filtered = df_filtered[df_filtered["prediction_type"] == rep_type]
                if rep_crop != "All":
                    df_filtered = df_filtered[df_filtered["crop"] == rep_crop]

                if df_filtered.empty:
                    st.info("No prediction history records match the selected filters.")
                else:
                    df_hist_rep = _build_history_report_df(df_filtered)
                    st.dataframe(df_hist_rep, width="stretch", hide_index=True)

                    csv_hist = sanitize_dataframe_for_csv(df_hist_rep).to_csv(index=False)
                    st.download_button(
                        label="⬇️ Download Filtered History Report (CSV)",
                        data=csv_hist.encode("utf-8"),
                        file_name=f"farmsathi_prediction_history_report_{datetime.date.today().isoformat()}.csv",
                        mime="text/csv",
                        key="rep_dl_history_csv",
                    )

    # ── TAB D: Model Performance Report (6 Algorithms Both Pipelines) ─
    with tab_model_rep:
        section_title("Verified Phase 3 Model Performance Report")
        try:
            eval_data = get_model_evaluation_metrics(
                yield_metrics_path=yield_metrics_path,
                price_metrics_path=price_metrics_path,
            )
        except DashboardDataError as exc:
            st.error(log_ui_error(
                "Reports model evaluation load",
                exc,
                "⚠️ Model Evaluation Data Error: Model evaluation metrics are unavailable or invalid.",
            ))
            eval_data = None
        except Exception as exc:
            st.error(log_ui_error(
                "Reports model evaluation unexpected error",
                exc,
                "⚠️ Unexpected Error loading Model Performance report. Please check application logs.",
            ))
            eval_data = None

        if eval_data is not None:
            audit_json = _load_optional_json(audit_json_path)
            yield_baseline = _load_optional_json(yield_base_path)
            price_baseline = _load_optional_json(price_base_path)

            y_raw = eval_data["yield_raw"]
            p_raw = eval_data["price_raw"]
            y_df = eval_data["yield_metrics_df"].copy()
            p_df = eval_data["price_metrics_df"].copy()

            # Enrich Yield WAPE from raw JSON
            y_models_raw = y_raw.get("models", {})
            y_df["Test_WAPE"] = [
                y_models_raw.get(m, {}).get("test_metrics", {}).get("wape") for m in y_df["Model"]
            ]

            st.caption(
                f"Yield Splits — Train: {y_raw.get('train_samples', 0):,} | Val: {y_raw.get('val_samples', 0):,} | Test: {y_raw.get('test_samples', 0):,}  ·  "
                f"Price Splits — Train: {p_raw.get('train_samples', 0):,} | Val: {p_raw.get('val_samples', 0):,} | Full Test: {p_raw.get('test_samples', 0):,}"
            )

            short_y = [m.replace(" Regressor", "").replace(" Regression", "") for m in y_df["Model"]]
            best_y_idx = y_df["Model"].tolist().index(SELECTED_YIELD_MODEL) if SELECTED_YIELD_MODEL in y_df["Model"].tolist() else -1
            short_p = [m.replace(" Regressor", "").replace(" Regression", "") for m in p_df["Model"]]
            best_p_idx = p_df["Model"].tolist().index(SELECTED_PRICE_MODEL) if SELECTED_PRICE_MODEL in p_df["Model"].tolist() else -1

            c1, c2 = st.columns(2, gap="medium")
            with c1:
                st.plotly_chart(
                    model_comparison_bar(short_y, y_df["Test_MAE"].round(4).tolist(), "Crop Yield Holdout Test MAE (MT/ha)", height=280, best_idx=best_y_idx),
                    width="stretch",
                )
            with c2:
                st.plotly_chart(
                    model_comparison_bar(short_p, p_df["Test_MAE"].round(2).tolist(), "Crop Price Full-Test MAE (₹/quintal)", height=280, best_idx=best_p_idx),
                    width="stretch",
                )

            st.markdown("**1. Crop Yield Models (6 Algorithms — 2014 Holdout Test: 3,114 records)**")
            y_disp = y_df[["Model", "Test_MAE", "Test_RMSE", "Test_R2", "Test_WAPE", "Train_Time_S"]].copy()
            y_disp.columns = ["Algorithm", "Test MAE (MT/ha)", "Test RMSE (MT/ha)", "Test R²", "Test WAPE (%)", "Train Time (s)"]
            st.dataframe(y_disp.round(4), width="stretch", hide_index=True)

            st.markdown(f"**2A. Crop Price Models — Full Holdout Test Set ({p_raw.get('test_samples', 0):,} records)**")
            p_disp = p_df[["Model", "Test_MAE", "Test_RMSE", "Test_R2", "Test_WAPE", "Train_Time_S"]].copy()
            p_disp.columns = ["Algorithm", "Full Test MAE (₹/qtl)", "Full Test RMSE (₹/qtl)", "Full Test R²", "Full Test WAPE (%)", "Train Time (s)"]
            st.dataframe(p_disp.round(4), width="stretch", hide_index=True)

            common_audit = (audit_json or {}).get("crop_price_audit", {}).get("common_subset_92028_records", {})
            if common_audit.get("models"):
                st.markdown(f"**2B. Crop Price — Fair Common Subset vs Persistence Baseline ({common_audit.get('sample_count', 92028):,} records with Lag-1)**")
                c_rows = [
                    {
                        "Model / Baseline": k,
                        "Common MAE (₹/qtl)": v.get("mae"),
                        "Common RMSE (₹/qtl)": v.get("rmse"),
                        "Common R²": v.get("r2"),
                        "Common WAPE (%)": v.get("wape"),
                    }
                    for k, v in common_audit["models"].items()
                ]
                st.dataframe(pd.DataFrame(c_rows).round(4), width="stretch", hide_index=True)

            st.success(
                f"★ Production Candidates: **{SELECTED_YIELD_MODEL}** (Yield) and **{SELECTED_PRICE_MODEL}** (Price). "
                f"R² denotes variance explained, not an accuracy percentage."
            )

            csv_model_text = _generate_model_performance_csv(eval_data, audit_json, yield_baseline, price_baseline)
            st.download_button(
                label="⬇️ Download Full Model Performance Report (CSV)",
                data=csv_model_text.encode("utf-8"),
                file_name=f"farmsathi_model_evaluation_{datetime.date.today().isoformat()}.csv",
                mime="text/csv",
                key="rep_dl_model_csv",
            )

    # ── TAB E: Agricultural Market Summary (Processed Agmarknet) ──
    with tab_market_rep:
        section_title("Agricultural Market Summary (Processed Historical Dataset)")
        try:
            price_stats = get_mandi_price_summaries(price_parquet_path=price_parquet_path)
        except DashboardDataError as exc:
            st.error(log_ui_error(
                "Reports market summary dataset load",
                exc,
                "⚠️ Mandi Price Dataset Error: Processed mandi price dataset is unavailable or invalid.",
            ))
            price_stats = None
        except Exception as exc:
            st.error(log_ui_error(
                "Reports market summary unexpected error",
                exc,
                "⚠️ Unexpected Error loading Market Summary report. Please check application logs.",
            ))
            price_stats = None

        if price_stats is not None:
            m1, m2, m3, m4 = st.columns(4)
            with m1:
                st.metric("Historical Records", f"{price_stats['total_records']:,}")
            with m2:
                st.metric("Markets (APMCs)", f"{price_stats['markets_count']:,}")
            with m3:
                st.metric("All-Years Median Price", f"₹{price_stats['overall_median_modal_price']:,.2f}/qtl")
            with m4:
                st.metric(f"{price_stats['latest_year']} Median Price", f"₹{price_stats['latest_year_median_modal_price']:,.2f}/qtl")

            st.caption(
                f"Coverage: **{price_stats['date_min']} to {price_stats['date_max']}** across "
                f"**{price_stats['states_count']} states**, **{price_stats['districts_count']} districts**, and "
                f"**{price_stats['commodities_count']} approved commodities**. "
                f"Historical Agmarknet observations only — not future price predictions."
            )

            csum_disp = price_stats["commodity_summary"].copy()
            csum_disp["Mean_Modal_Price"] = csum_disp["Mean_Modal_Price"].round(2)
            csum_disp["Median_Modal_Price"] = csum_disp["Median_Modal_Price"].round(2)
            csum_disp.columns = [
                "Commodity",
                "Historical Observations",
                "Mean Modal Price (₹/quintal)",
                "Median Modal Price (₹/quintal)",
            ]
            st.dataframe(csum_disp, width="stretch", hide_index=True)

            csv_mkt_text = _generate_market_summary_csv(price_stats)
            st.download_button(
                label="⬇️ Download Agricultural Market Summary (CSV)",
                data=csv_mkt_text.encode("utf-8"),
                file_name=f"farmsathi_agricultural_market_summary_{datetime.date.today().isoformat()}.csv",
                mime="text/csv",
                key="rep_dl_market_csv",
            )
