"""
FarmSathi Pro – Page 5: Model Analytics
Verified Phase 3 Machine Learning evaluation across all six trained regression algorithms
(Ridge, Decision Tree, Random Forest, XGBoost, LightGBM, CatBoost) for Yield & Price pipelines.
"""
from __future__ import annotations

import os
import json
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st

from components.charts import model_comparison_bar, grouped_bar_chart
from utils.helpers import section_title, info_panel, get_test_path_override, log_ui_error
from services.dashboard_service import (
    DashboardDataError,
    get_model_evaluation_metrics,
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_AUDIT_JSON = os.path.join(BASE_DIR, "ml_training", "results", "model_evaluation_audit.json")
DEFAULT_YIELD_BASELINE_JSON = os.path.join(BASE_DIR, "ml_training", "results", "crop_yield_baseline_metrics.json")
DEFAULT_PRICE_BASELINE_JSON = os.path.join(BASE_DIR, "ml_training", "results", "crop_price_baseline_metrics.json")

SELECTED_YIELD_MODEL = "XGBoost Regressor"
SELECTED_PRICE_MODEL = "LightGBM Regressor"


def _load_optional_json(path: str, label: str) -> tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Safely load supplementary audit/baseline JSON metrics without masking errors."""
    if not os.path.exists(path):
        return None, f"{label} artifact is missing."
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return None, f"{label} JSON must be an object."
        return data, None
    except Exception as exc:
        return None, log_ui_error(f"{label} JSON load", exc, f"Failed to parse {label} file.")


def _render_algorithm_card(
    name: str,
    val_mae: float,
    val_r2: float,
    test_mae: float,
    test_rmse: float,
    test_r2: float,
    test_wape: Optional[float],
    train_time_s: Optional[float],
    unit_label: str,
    is_selected: bool = False,
) -> None:
    """Render an authentic 6-model evaluation card preserving the SaaS card aesthetic."""
    badge_html = (
        '<span class="fs-badge fs-badge-green" style="margin-left:0.4rem;">★ Selected Production Model</span>'
        if is_selected
        else ""
    )
    border_style = (
        "border: 2px solid #166534; box-shadow: 0 4px 14px rgba(22, 101, 52, 0.12);"
        if is_selected
        else "border: 1px solid #E5E7EB;"
    )
    wape_str = f"{test_wape:.2f}%" if test_wape is not None else "N/A"
    time_str = f"{train_time_s:.2f}s" if train_time_s is not None else "N/A"

    st.markdown(
        f"""<div style="background:#FFFFFF;border-radius:12px;padding:1.15rem;{border_style}margin-bottom:0.75rem;height:100%;">
        <div style="font-family:'Plus Jakarta Sans',sans-serif;font-size:0.96rem;font-weight:700;color:#172B22;margin-bottom:0.75rem;display:flex;align-items:center;justify-content:space-between;gap:0.4rem;flex-wrap:wrap;">
          <span>{name}</span>
          {badge_html}
        </div>
        <div style="font-size:0.72rem;font-weight:700;color:#64748B;text-transform:uppercase;letter-spacing:0.04em;margin-bottom:0.25rem;">Holdout Test Metrics</div>
        <div style="display:flex;justify-content:space-between;padding:0.2rem 0;font-size:0.84rem;">
          <span style="color:#64748B;">Test MAE</span>
          <span style="font-weight:700;color:#172B22;">{test_mae:,.4f} {unit_label}</span>
        </div>
        <div style="display:flex;justify-content:space-between;padding:0.2rem 0;font-size:0.84rem;">
          <span style="color:#64748B;">Test RMSE</span>
          <span style="font-weight:700;color:#172B22;">{test_rmse:,.4f} {unit_label}</span>
        </div>
        <div style="display:flex;justify-content:space-between;padding:0.2rem 0;font-size:0.84rem;">
          <span style="color:#64748B;">Test R²</span>
          <span style="font-weight:700;color:#166534;">{test_r2:.4f}</span>
        </div>
        <div style="display:flex;justify-content:space-between;padding:0.2rem 0;font-size:0.84rem;">
          <span style="color:#64748B;">Test WAPE</span>
          <span style="font-weight:700;color:#172B22;">{wape_str}</span>
        </div>
        <div style="height:1px;background:#F1F5F9;margin:0.45rem 0;"></div>
        <div style="font-size:0.72rem;font-weight:700;color:#64748B;text-transform:uppercase;letter-spacing:0.04em;margin-bottom:0.2rem;">Validation & Compute</div>
        <div style="display:flex;justify-content:space-between;padding:0.18rem 0;font-size:0.81rem;">
          <span style="color:#64748B;">Val MAE / Val R²</span>
          <span style="font-weight:600;color:#334155;">{val_mae:,.4f} / {val_r2:.4f}</span>
        </div>
        <div style="display:flex;justify-content:space-between;padding:0.18rem 0;font-size:0.81rem;">
          <span style="color:#64748B;">Train Time</span>
          <span style="font-weight:600;color:#334155;">{time_str}</span>
        </div>
        </div>""",
        unsafe_allow_html=True,
    )


def _render_cards_grid(df_models: pd.DataFrame, selected_name: str, unit_label: str) -> None:
    """Render 6 algorithm evaluation cards in a clean 3x2 grid."""
    rows_list = df_models.to_dict("records")
    for row_start in range(0, len(rows_list), 3):
        chunk = rows_list[row_start:row_start + 3]
        cols = st.columns(3, gap="small")
        for col, m in zip(cols, chunk):
            with col:
                _render_algorithm_card(
                    name=m["Model"],
                    val_mae=float(m["Val_MAE"]),
                    val_r2=float(m["Val_R2"]),
                    test_mae=float(m["Test_MAE"]),
                    test_rmse=float(m["Test_RMSE"]),
                    test_r2=float(m["Test_R2"]),
                    test_wape=float(m["Test_WAPE"]) if pd.notna(m.get("Test_WAPE")) else None,
                    train_time_s=float(m["Train_Time_S"]) if pd.notna(m.get("Train_Time_S")) else None,
                    unit_label=unit_label,
                    is_selected=(m["Model"] == selected_name),
                )


def _render_yield_tab(
    yield_raw: Dict[str, Any],
    yield_df: pd.DataFrame,
    yield_baseline: Optional[Dict[str, Any]],
) -> None:
    """Render verified Crop Yield evaluation results across all 6 algorithms."""
    train_n = int(yield_raw.get("train_samples", 0))
    val_n = int(yield_raw.get("val_samples", 0))
    test_n = int(yield_raw.get("test_samples", 0))

    st.markdown(
        f"""<div style="background:#F0FDF4;border:1px solid #BBF7D0;border-radius:8px;padding:0.8rem 1rem;margin-bottom:1rem;color:#166534;font-size:0.88rem;">
        <b>Yield Regression Pipeline (MT/ha):</b> Positive-yield prediction across 9 approved crops using temporal split:
        <b>Train (1997–2011):</b> {train_n:,} rows &nbsp;|&nbsp;
        <b>Validation (2012–2013):</b> {val_n:,} rows &nbsp;|&nbsp;
        <b>Holdout Test (2014):</b> {test_n:,} rows (0 zero-yield cases; 230 historical zero cases isolated).
        </div>""",
        unsafe_allow_html=True,
    )

    # Enrich Yield DataFrame with WAPE from raw JSON
    wape_list: List[Optional[float]] = []
    models_dict = yield_raw.get("models", {})
    for m_name in yield_df["Model"]:
        w = models_dict.get(m_name, {}).get("test_metrics", {}).get("wape")
        wape_list.append(float(w) if w is not None else None)
    df = yield_df.copy()
    df["Test_WAPE"] = wape_list

    # ── Selected Production Candidate Rationale ───────────────────
    info_panel(
        f"🏆 Selected Production Candidate: {SELECTED_YIELD_MODEL}",
        """
        <div style="font-size:0.88rem;line-height:1.55;">
          <b>XGBoost Regressor</b> (<code>yield_xgboost_regressor.joblib</code>) is the selected production candidate for Crop Yield estimation—chosen for balanced generalization rather than winning every single isolated metric:
          <ul style="margin:0.35rem 0 0 1.2rem;">
            <li><b>Lowest Test & Validation MAE:</b> Achieves Test MAE <b>1.1270 MT/ha</b> (beating the Hierarchical Median Baseline's 1.1419 MT/ha) and Validation MAE <b>1.0691 MT/ha</b>.</li>
            <li><b>Metric Trade-offs:</b> CatBoost achieved slightly higher Test R² (0.7913 vs 0.7888) and lower Test RMSE (2.7306 vs 2.7472), but suffered severe validation instability (Val R² = 0.2030 vs XGBoost 0.6517) on vegetable yield outliers.</li>
            <li><b>Deployment Profile:</b> Trains in <b>3.87s</b> with sub-millisecond inference latency and lightweight binary serialization.</li>
          </ul>
        </div>
        """,
    )
    st.markdown("<br>", unsafe_allow_html=True)

    # ── 6 Algorithm Cards ─────────────────────────────────────────
    section_title("All 6 Algorithms — Validation vs Holdout Test Cards (MT/ha)")
    _render_cards_grid(df, SELECTED_YIELD_MODEL, unit_label="MT/ha")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Comparative Bar Charts (Holdout Test Set: 3,114 records) ──
    section_title(f"Holdout Test Comparison (2014 Holdout: {test_n:,} records)")
    short_names = [m.replace(" Regressor", "").replace(" Regression", "") for m in df["Model"]]
    best_idx = df["Model"].tolist().index(SELECTED_YIELD_MODEL) if SELECTED_YIELD_MODEL in df["Model"].tolist() else -1

    c1, c2, c3 = st.columns(3, gap="small")
    with c1:
        st.plotly_chart(
            model_comparison_bar(short_names, df["Test_MAE"].round(4).tolist(), "Test MAE in MT/ha (Lower is Better)", height=290, best_idx=best_idx),
            width="stretch",
        )
    with c2:
        st.plotly_chart(
            model_comparison_bar(short_names, df["Test_RMSE"].round(4).tolist(), "Test RMSE in MT/ha (Lower is Better)", height=290, best_idx=best_idx),
            width="stretch",
        )
    with c3:
        st.plotly_chart(
            model_comparison_bar(short_names, df["Test_R2"].round(4).tolist(), "Test R² Score (Higher is Better)", height=290, best_idx=best_idx),
            width="stretch",
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Validation vs Test Generalization & Training Time Charts ──
    section_title("Validation vs Test Generalization & Training Compute")
    diag_df = df.copy()
    diag_df["Algorithm"] = short_names

    d1, d2 = st.columns([1.15, 1], gap="medium")
    with d1:
        st.plotly_chart(
            grouped_bar_chart(
                diag_df,
                x="Algorithm",
                y_cols=["Val_MAE", "Test_MAE"],
                title="Validation (2012–2013, 7,306 rows) vs Test (2014, 3,114 rows) MAE (MT/ha)",
                height=330,
            ),
            width="stretch",
        )
    with d2:
        st.plotly_chart(
            model_comparison_bar(
                short_names,
                diag_df["Train_Time_S"].round(2).tolist(),
                "Training Time in Seconds (Lower is Faster)",
                height=330,
                best_idx=best_idx,
            ),
            width="stretch",
        )

    # ── Complete Evaluation Matrix (Test vs Validation Separated) ─
    st.markdown("<br>", unsafe_allow_html=True)
    section_title("Comprehensive Yield Evaluation Matrix (Same 3,114 Holdout Records)")
    table_df = df[[
        "Model", "Val_MAE", "Val_RMSE", "Val_R2",
        "Test_MAE", "Test_RMSE", "Test_R2", "Test_WAPE", "Train_Time_S"
    ]].copy()
    table_df.columns = [
        "Algorithm", "Val MAE (MT/ha)", "Val RMSE (MT/ha)", "Val R²",
        "Test MAE (MT/ha)", "Test RMSE (MT/ha)", "Test R²", "Test WAPE (%)", "Train Time (s)"
    ]
    if yield_baseline:
        bv = yield_baseline.get("val_metrics", {})
        bt = yield_baseline.get("test_metrics", {})
        base_row = pd.DataFrame([{
            "Algorithm": "Benchmark: Hierarchical Median Baseline",
            "Val MAE (MT/ha)": bv.get("mae"),
            "Val RMSE (MT/ha)": bv.get("rmse"),
            "Val R²": bv.get("r2"),
            "Test MAE (MT/ha)": bt.get("mae"),
            "Test RMSE (MT/ha)": bt.get("rmse"),
            "Test R²": bt.get("r2"),
            "Test WAPE (%)": None,
            "Train Time (s)": None,
        }])
        table_df = pd.concat([base_row, table_df], ignore_index=True)

    table_df["Production Role"] = [
        "Selected Production Model" if m == SELECTED_YIELD_MODEL else ("Benchmark Baseline" if "Baseline" in m else "Evaluated Candidate")
        for m in table_df["Algorithm"]
    ]
    st.dataframe(table_df.round(4), width="stretch", hide_index=True)


def _render_price_tab(
    price_raw: Dict[str, Any],
    price_df: pd.DataFrame,
    price_baseline: Optional[Dict[str, Any]],
    audit_json: Optional[Dict[str, Any]],
) -> None:
    """Render verified Crop Price evaluation results across all 6 algorithms with strict subset separation."""
    train_n = int(price_raw.get("train_samples", 0))
    val_n = int(price_raw.get("val_samples", 0))
    test_n = int(price_raw.get("test_samples", 0))
    known_n = int(price_raw.get("test_known_market_samples", 0))
    unseen_n = int(price_raw.get("test_unseen_market_samples", 0))

    st.markdown(
        f"""<div style="background:#F0FDF4;border:1px solid #BBF7D0;border-radius:8px;padding:0.8rem 1rem;margin-bottom:1rem;color:#166534;font-size:0.88rem;">
        <b>Price Regression Pipeline (₹/quintal):</b> Chronological split with strictly prior lags (zero future leakage):
        <b>Train (≤ Aug 2025):</b> {train_n:,} rows &nbsp;|&nbsp;
        <b>Validation (Sep–Dec 2025):</b> {val_n:,} rows &nbsp;|&nbsp;
        <b>Full Holdout Test (Jan–Apr 2026):</b> {test_n:,} rows ({known_n:,} known markets, {unseen_n:,} unseen APMC-suffixed markets).
        </div>""",
        unsafe_allow_html=True,
    )

    # ── Selected Production Candidate Rationale ───────────────────
    info_panel(
        f"🏆 Selected Production Candidate: {SELECTED_PRICE_MODEL}",
        """
        <div style="font-size:0.88rem;line-height:1.55;">
          <b>LightGBM Regressor</b> (<code>price_lightgbm_regressor.joblib</code>) is the selected production candidate for Crop Price prediction—chosen for latency, known-market accuracy, and native missing-value handling rather than winning every raw metric:
          <ul style="margin:0.35rem 0 0 1.2rem;">
            <li><b>100% Operational Coverage & Speed:</b> Trains on 2.85M rows in <b>45.38s</b> (~7× faster than Random Forest's 311.42s) and achieves Full-Test MAE <b>₹229.51/qtl</b> (WAPE 8.43%, R² 0.9258).</li>
            <li><b>Metric Trade-offs:</b> Random Forest had a marginally lower Full-Test MAE (₹229.16 vs ₹229.51/qtl) and RMSE (484.65 vs 513.11), and Lag-1 Persistence had lower MAE (₹154.52/qtl) on the 92,028-record subset where prior quotes existed—but Persistence is <b>undefined on 10,940 boundary arrivals</b> (0% coverage) and Random Forest is heavier for live serving.</li>
            <li><b>Best Known-Market Generalization & Native NaN Routing:</b> Ranks #1 on Known Markets (MAE ₹299.25/qtl, R² 0.8106) and handles missing lag features natively without artificial median imputation.</li>
          </ul>
        </div>
        """,
    )
    st.markdown("<br>", unsafe_allow_html=True)

    # ── 6 Algorithm Cards (Full 102,968-record Test Set & 200,206-record Val Set) ─
    section_title(f"All 6 Algorithms — Validation vs Full Holdout Test Cards ({test_n:,} records)")
    _render_cards_grid(price_df, SELECTED_PRICE_MODEL, unit_label="₹/qtl")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Full Holdout Test Comparison Charts (102,968 records) ─────
    section_title(f"Full Holdout Test Comparison (All {test_n:,} records, 100% ML Coverage)")
    short_names = [m.replace(" Regressor", "").replace(" Regression", "") for m in price_df["Model"]]
    best_idx = price_df["Model"].tolist().index(SELECTED_PRICE_MODEL) if SELECTED_PRICE_MODEL in price_df["Model"].tolist() else -1

    c1, c2, c3 = st.columns(3, gap="small")
    with c1:
        st.plotly_chart(
            model_comparison_bar(short_names, price_df["Test_MAE"].round(2).tolist(), "Full Test MAE in ₹/qtl (Lower is Better)", height=290, best_idx=best_idx),
            width="stretch",
        )
    with c2:
        st.plotly_chart(
            model_comparison_bar(short_names, price_df["Test_WAPE"].round(2).tolist(), "Full Test WAPE in % (Lower is Better)", height=290, best_idx=best_idx),
            width="stretch",
        )
    with c3:
        st.plotly_chart(
            model_comparison_bar(short_names, price_df["Test_R2"].round(4).tolist(), "Full Test R² Score (Higher is Better)", height=290, best_idx=best_idx),
            width="stretch",
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Validation vs Full Test & Training Time Charts ────────────
    section_title("Validation vs Full Test Generalization & Training Compute")
    diag_df = price_df.copy()
    diag_df["Algorithm"] = short_names

    d1, d2 = st.columns([1.15, 1], gap="medium")
    with d1:
        st.plotly_chart(
            grouped_bar_chart(
                diag_df,
                x="Algorithm",
                y_cols=["Val_MAE", "Test_MAE"],
                title=f"Validation ({val_n:,} rows) vs Full Test ({test_n:,} rows) MAE (₹/qtl)",
                height=330,
            ),
            width="stretch",
        )
    with d2:
        st.plotly_chart(
            model_comparison_bar(
                short_names,
                diag_df["Train_Time_S"].round(2).tolist(),
                "Training Time on 2.85M Rows in Seconds (Lower is Faster)",
                height=330,
                best_idx=best_idx,
            ),
            width="stretch",
        )

    # ── Strict Population-Separated Evaluation Tables ─────────────
    st.markdown("<br>", unsafe_allow_html=True)
    section_title(f"Population 1: Full Holdout Test Evaluation ({test_n:,} records — All 6 ML Models)")
    full_tbl = price_df[[
        "Model", "Val_MAE", "Val_RMSE", "Val_R2",
        "Test_MAE", "Test_RMSE", "Test_R2", "Test_WAPE", "Train_Time_S"
    ]].copy()
    full_tbl.columns = [
        "Algorithm", "Val MAE (₹/qtl)", "Val RMSE (₹/qtl)", "Val R²",
        "Full Test MAE (₹/qtl)", "Full Test RMSE (₹/qtl)", "Full Test R²", "Full Test WAPE (%)", "Train Time (s)"
    ]
    full_tbl["Production Role"] = [
        "Selected Production Model" if m == SELECTED_PRICE_MODEL else "Evaluated Candidate"
        for m in full_tbl["Algorithm"]
    ]
    st.dataframe(full_tbl.round(4), width="stretch", hide_index=True)

    if price_baseline:
        pb_t = price_baseline.get("test_metrics", {}).get("persistence", {})
        st.caption(
            f"ℹ️ Note: Lag-1 Persistence Baseline covers {pb_t.get('covered_records', 92028):,} of {test_n:,} test records "
            f"({pb_t.get('coverage_pct', 89.38):.2f}%) and is undefined on the remaining 10,940 boundary arrivals. "
            f"Do not compare full-test ML metrics (102,968 rows) directly with 92,028-row baseline metrics — see Population 2 below."
        )

    # Population 2: Fair Apples-to-Apples Common Subset (92,028 records) from audit JSON
    common_audit = (audit_json or {}).get("crop_price_audit", {}).get("common_subset_92028_records", {})
    common_models = common_audit.get("models", {})
    if common_models:
        st.markdown("<br>", unsafe_allow_html=True)
        section_title(f"Population 2: Fair Baseline vs ML Common Subset ({common_audit.get('sample_count', 92028):,} identical records with Lag-1)")
        common_rows = []
        for m_name, metrics in common_models.items():
            common_rows.append({
                "Model / Baseline": m_name,
                "Common Subset MAE (₹/qtl)": metrics.get("mae"),
                "Common Subset RMSE (₹/qtl)": metrics.get("rmse"),
                "Common Subset R²": metrics.get("r2"),
                "Common Subset WAPE (%)": metrics.get("wape"),
            })
        st.dataframe(pd.DataFrame(common_rows).round(4), width="stretch", hide_index=True)

    # Population 3: Known vs Unseen Market Audit Breakdown
    mkt_audit = (audit_json or {}).get("crop_price_audit", {}).get("unseen_market_audit", {})
    known_grp = mkt_audit.get("known_markets_group", {})
    unseen_grp = mkt_audit.get("unseen_markets_group", {})
    if known_grp.get("models") and unseen_grp.get("models"):
        st.markdown("<br>", unsafe_allow_html=True)
        section_title("Population 3: Known vs Unseen Markets Breakdown (2026 Holdout)")
        sub_rows = []
        for m_name in known_grp["models"]:
            km = known_grp["models"].get(m_name, {})
            um = unseen_grp["models"].get(m_name, {})
            sub_rows.append({
                "Algorithm": m_name,
                f"Known Markets MAE ({known_grp.get('records', 2088):,} recs)": km.get("mae"),
                "Known R²": km.get("r2"),
                "Known WAPE (%)": km.get("wape"),
                f"Unseen Markets MAE ({unseen_grp.get('records', 100880):,} recs)": um.get("mae"),
                "Unseen R²": um.get("r2"),
                "Unseen WAPE (%)": um.get("wape"),
            })
        st.dataframe(pd.DataFrame(sub_rows).round(4), width="stretch", hide_index=True)


def render() -> None:
    yield_metrics_path = get_test_path_override("_yield_metrics_path")
    price_metrics_path = get_test_path_override("_price_metrics_path")
    audit_json_path = get_test_path_override("_audit_json_path") or DEFAULT_AUDIT_JSON
    yield_base_path = get_test_path_override("_yield_baseline_path") or DEFAULT_YIELD_BASELINE_JSON
    price_base_path = get_test_path_override("_price_baseline_path") or DEFAULT_PRICE_BASELINE_JSON

    st.info(
        "🤖 **Verified Phase 3 Model Evaluation:** Displaying authentic validation and holdout test "
        "metrics across all six trained regression algorithms per pipeline. "
        "Selected production candidates: **XGBoost Regressor** (Yield) and **LightGBM Regressor** (Price)."
    )

    # ── Load Authoritative Evaluation Metrics Safely ──────────────
    try:
        eval_data = get_model_evaluation_metrics(
            yield_metrics_path=yield_metrics_path,
            price_metrics_path=price_metrics_path,
        )
    except DashboardDataError as exc:
        st.error(log_ui_error(
            "Model Analytics metrics load",
            exc,
            "⚠️ Model Evaluation Data Error: Evaluation metrics artifacts are unavailable or invalid.",
        ))
        return
    except Exception as exc:
        st.error(log_ui_error(
            "Model Analytics unexpected error",
            exc,
            "⚠️ Unexpected Error Loading Model Metrics. Please check application logs.",
        ))
        return

    audit_json, audit_err = _load_optional_json(audit_json_path, "Model Evaluation Audit")
    yield_baseline, _ = _load_optional_json(yield_base_path, "Yield Baseline")
    price_baseline, _ = _load_optional_json(price_base_path, "Price Baseline")

    if audit_err:
        st.warning(f"ℹ️ Supplementary audit breakdown unavailable: {audit_err}")

    # ── Metric Glossary Expander ──────────────────────────────────
    with st.expander("📘 Regression Evaluation Metrics Reference (Not Accuracy Percentages)", expanded=False):
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.markdown(
                """<div class="fs-card" style="height:100%;">
                <div style="font-family:'Plus Jakarta Sans',sans-serif;font-weight:700;color:#14532D;font-size:1.0rem;">MAE</div>
                <div style="font-size:0.78rem;color:#64748B;font-weight:600;margin-bottom:0.35rem;">Mean Absolute Error</div>
                <div style="font-size:0.82rem;color:#172B22;line-height:1.45;">
                  Average absolute error magnitude in natural units (MT/ha or ₹/qtl). Lower is better.
                </div>
                </div>""",
                unsafe_allow_html=True,
            )
        with m2:
            st.markdown(
                """<div class="fs-card" style="height:100%;">
                <div style="font-family:'Plus Jakarta Sans',sans-serif;font-weight:700;color:#14532D;font-size:1.0rem;">RMSE</div>
                <div style="font-size:0.78rem;color:#64748B;font-weight:600;margin-bottom:0.35rem;">Root Mean Squared Error</div>
                <div style="font-size:0.82rem;color:#172B22;line-height:1.45;">
                  Penalizes large outlier errors more strongly than MAE. Expressed in target units. Lower is better.
                </div>
                </div>""",
                unsafe_allow_html=True,
            )
        with m3:
            st.markdown(
                """<div class="fs-card" style="height:100%;">
                <div style="font-family:'Plus Jakarta Sans',sans-serif;font-weight:700;color:#14532D;font-size:1.0rem;">R² Score</div>
                <div style="font-size:0.78rem;color:#64748B;font-weight:600;margin-bottom:0.35rem;">Coefficient of Determination</div>
                <div style="font-size:0.82rem;color:#172B22;line-height:1.45;">
                  Proportion of target variance explained by features. <b>R² is not an accuracy percentage.</b>
                </div>
                </div>""",
                unsafe_allow_html=True,
            )
        with m4:
            st.markdown(
                """<div class="fs-card" style="height:100%;">
                <div style="font-family:'Plus Jakarta Sans',sans-serif;font-weight:700;color:#14532D;font-size:1.0rem;">WAPE (%)</div>
                <div style="font-size:0.78rem;color:#64748B;font-weight:600;margin-bottom:0.35rem;">Weighted Absolute % Error</div>
                <div style="font-size:0.82rem;color:#172B22;line-height:1.45;">
                  Sum of absolute errors divided by sum of actuals (defined when Σ|y| > 0; not strictly bounded by 100%).
                </div>
                </div>""",
                unsafe_allow_html=True,
            )

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Tabs: Crop Yield Models & Crop Price Models ───────────────
    tab_yield_models, tab_price_models = st.tabs([
        "🌾 Crop Yield Predictive Models (6 Algorithms)",
        "💰 Crop Market Price Predictive Models (6 Algorithms)",
    ])

    with tab_yield_models:
        _render_yield_tab(
            yield_raw=eval_data["yield_raw"],
            yield_df=eval_data["yield_metrics_df"],
            yield_baseline=yield_baseline,
        )

    with tab_price_models:
        _render_price_tab(
            price_raw=eval_data["price_raw"],
            price_df=eval_data["price_metrics_df"],
            price_baseline=price_baseline,
            audit_json=audit_json,
        )
