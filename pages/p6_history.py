"""
FarmSathi Pro – Page 6: Prediction History
View, filter, search & export persistent Yield and Price ML predictions from SQLite
"""
from __future__ import annotations

import io
import datetime
import streamlit as st
import pandas as pd

from components.cards import stat_card
from utils.helpers import section_title, get_test_path_override, log_ui_error
from utils.formatting import sanitize_dataframe_for_csv
from services.prediction_engine import APPROVED_CROPS
from services.history_service import (
    HistoryServiceError,
    get_all_predictions,
    get_prediction_counts,
    clear_predictions,
)
from services.dashboard_service import invalidate_dashboard_cache


def _format_display_table(df_subset: pd.DataFrame) -> pd.DataFrame:
    """Format raw SQLite history columns into clean user-facing columns."""
    out = df_subset.copy()
    out["market"] = out["market"].fillna("—").replace("", "—")
    out["predicted_value"] = pd.to_numeric(out["predicted_value"], errors="coerce").round(2)
    out = out.rename(
        columns={
            "prediction_id":   "Prediction ID",
            "prediction_type": "Type",
            "crop":            "Crop",
            "state":           "State",
            "district":        "District",
            "market":          "Market",
            "prediction_date": "Prediction Date",
            "predicted_value": "Predicted Value",
            "unit":            "Unit",
            "model_name":      "Model Name",
            "created_at":      "Submitted At",
        }
    )
    out.index = range(1, len(out) + 1)
    return out


def render() -> None:
    db_path = get_test_path_override("_history_db_path")

    # ── Top Status Banner & Refresh Control ───────────────────────
    top_info_col, refresh_col = st.columns([4.2, 1.0], gap="small")
    with top_info_col:
        st.info(
            "🗄️ **Persistent SQLite History:** Displays genuine Yield and Price ML predictions "
            "saved during live inference sessions."
        )
    with refresh_col:
        if st.button("🔄 Refresh History", key="ph_refresh_btn", width="stretch"):
            invalidate_dashboard_cache()
            st.rerun()

    # ── Retrieve Actual Records from SQLite ───────────────────────
    try:
        df_raw = get_all_predictions(db_path=db_path)
        counts = get_prediction_counts(db_path=db_path)
    except HistoryServiceError as exc:
        st.error(log_ui_error(
            "Prediction History load",
            exc,
            "⚠️ Database Error: Unable to load prediction history from local storage.",
        ))
        return
    except Exception as exc:
        st.error(log_ui_error(
            "Prediction History unexpected error",
            exc,
            "⚠️ Unexpected Error: Failed to read prediction history. Please check application logs.",
        ))
        return

    total_records = counts["total"]
    yield_cnt = counts["yield"]
    price_cnt = counts["price"]

    # ── Summary KPI Cards ─────────────────────────────────────────
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        stat_card("📋", "Total Stored Records", str(total_records), "SQLite persistent store", "forest")
    with k2:
        stat_card("🌾", "Yield Predictions", str(yield_cnt), "XGBoost Regressor runs", "emerald")
    with k3:
        stat_card("💰", "Price Predictions", str(price_cnt), "LightGBM Regressor runs", "amber")
    with k4:
        stat_card("⚡", "Predictive Engine", "Live ML Models", "XGBoost & LightGBM", "blue")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Empty State Handling ──────────────────────────────────────
    if df_raw.empty:
        st.markdown(
            """
            <div class="fs-card" style="text-align:center;padding:2.2rem 1.5rem;">
              <div style="font-size:2.4rem;margin-bottom:0.5rem;">📭</div>
              <div style="font-family:'Plus Jakarta Sans',sans-serif;font-size:1.15rem;font-weight:700;color:#14532D;margin-bottom:0.35rem;">
                No Predictions Recorded Yet
              </div>
              <div style="font-size:0.92rem;color:#64748B;max-width:560px;margin:0 auto;">
                Your SQLite prediction history is currently empty. Run a Crop Yield or Crop Price
                prediction to log real model outputs here automatically.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("<br>", unsafe_allow_html=True)
        nav_c1, nav_c2, _ = st.columns([1.3, 1.3, 2.4])
        with nav_c1:
            if st.button("🌾 Go to Yield Prediction →", key="ph_empty_yield_nav", type="primary", width="stretch"):
                st.session_state["current_page"] = "Crop_Yield_Prediction"
                st.rerun()
        with nav_c2:
            if st.button("💰 Go to Price Prediction →", key="ph_empty_price_nav", width="stretch"):
                st.session_state["current_page"] = "Crop_Price_Prediction"
                st.rerun()
        return

    # ── Prepare Dynamic Crop & Date Bounds ────────────────────────
    parsed_dates = pd.to_datetime(df_raw["prediction_date"], errors="coerce").dt.date
    valid_dates = parsed_dates.dropna()
    min_avail_date = valid_dates.min() if not valid_dates.empty else datetime.date.today() - datetime.timedelta(days=30)
    max_avail_date = valid_dates.max() if not valid_dates.empty else datetime.date.today()

    crop_choices = ["All"] + sorted(
        set(APPROVED_CROPS) | set(df_raw["crop"].dropna().astype(str).unique().tolist())
    )

    # ── Filter Container ──────────────────────────────────────────
    with st.expander("🔍 Search & Filter Historical Predictions", expanded=True):
        s1, s2, s3 = st.columns([1.4, 1.0, 1.1])
        with s1:
            search_query = st.text_input(
                "Search by Crop, Location, or ID",
                placeholder="e.g. Rice, Telangana, Nashik, Lasalgaon, YLD-",
                max_chars=100,
                key="ph_search_query",
            )
        with s2:
            filter_type = st.selectbox("Prediction Type", ["All", "Yield", "Price"], key="ph_filter_type")
        with s3:
            filter_crop = st.selectbox("Crop", crop_choices, key="ph_filter_crop")

        d1, d2, _ = st.columns([1.0, 1.0, 1.5])
        with d1:
            start_date = st.date_input("Prediction Date From", value=min_avail_date, key="ph_date_from")
        with d2:
            end_date = st.date_input("Prediction Date To", value=max_avail_date, key="ph_date_to")

    if start_date > end_date:
        st.warning("⚠️ 'Prediction Date From' cannot be later than 'Prediction Date To'. Showing unfiltered dates.")
        df = df_raw.copy()
    else:
        date_mask = (parsed_dates >= start_date) & (parsed_dates <= end_date)
        df = df_raw[date_mask.fillna(False)].copy()

    # Apply text, type, and crop filters
    if search_query and search_query.strip():
        q = search_query.strip()
        mask = (
            df["crop"].astype(str).str.contains(q, case=False, na=False, regex=False)
            | df["state"].astype(str).str.contains(q, case=False, na=False, regex=False)
            | df["district"].astype(str).str.contains(q, case=False, na=False, regex=False)
            | df["market"].fillna("").astype(str).str.contains(q, case=False, na=False, regex=False)
            | df["prediction_id"].astype(str).str.contains(q, case=False, na=False, regex=False)
        )
        df = df[mask]
    if filter_type != "All":
        df = df[df["prediction_type"] == filter_type]
    if filter_crop != "All":
        df = df[df["crop"] == filter_crop]

    # ── Tabs for Table Views ──────────────────────────────────────
    tab_all, tab_yield, tab_price = st.tabs([
        f"All Predictions ({len(df)})",
        f"Yield Records Only ({len(df[df['prediction_type'] == 'Yield'])})",
        f"Price Records Only ({len(df[df['prediction_type'] == 'Price'])})",
    ])

    def render_data_table(data_subset: pd.DataFrame, key_suffix: str) -> None:
        if data_subset.empty:
            st.info("No stored prediction records match the chosen filter criteria.")
            return

        display_df = _format_display_table(data_subset)

        st.dataframe(
            display_df,
            width="stretch",
            column_config={
                "Prediction ID":   st.column_config.TextColumn("Prediction ID", width=155),
                "Type":            st.column_config.TextColumn("Type", width=75),
                "Crop":            st.column_config.TextColumn("Crop", width=115),
                "State":           st.column_config.TextColumn("State", width=125),
                "District":        st.column_config.TextColumn("District", width=120),
                "Market":          st.column_config.TextColumn("Market / APMC", width=135),
                "Prediction Date": st.column_config.TextColumn("Prediction Date", width=115),
                "Predicted Value": st.column_config.NumberColumn("Predicted Value", format="%.2f", width=115),
                "Unit":            st.column_config.TextColumn("Unit", width=95),
                "Model Name":      st.column_config.TextColumn("Model Name", width=210),
                "Submitted At":    st.column_config.TextColumn("Submitted At (UTC)", width=165),
            },
            hide_index=False,
            key=f"history_table_{key_suffix}",
        )

        # Export CSV Button
        csv_buffer = io.StringIO()
        sanitize_dataframe_for_csv(display_df).to_csv(csv_buffer, index=False)
        st.download_button(
            label="⬇️ Download Filtered Records as CSV",
            data=csv_buffer.getvalue().encode("utf-8"),
            file_name=f"farmsathi_prediction_history_{key_suffix}.csv",
            mime="text/csv",
            key=f"btn_dl_{key_suffix}",
        )

    with tab_all:
        render_data_table(df, "all")

    with tab_yield:
        render_data_table(df[df["prediction_type"] == "Yield"], "yield")

    with tab_price:
        render_data_table(df[df["prediction_type"] == "Price"], "price")

    # ── Clear History Action ──────────────────────────────────────
    st.markdown("---")
    section_title("History Storage Management")

    if st.button("🗑️ Clear Stored History Records", key="ph_clear_trigger", type="secondary"):
        st.session_state["confirm_clear"] = True

    if st.session_state.get("confirm_clear"):
        st.warning("⚠️ Are you sure you want to permanently delete all stored SQLite prediction records?")
        b1, b2, _ = st.columns([1, 1, 3])
        with b1:
            if st.button("✅ Yes, Clear All", key="ph_clear_confirm", type="primary"):
                try:
                    clear_predictions(db_path=db_path)
                    invalidate_dashboard_cache()
                    st.session_state.pop("_yield_last_saved_payload", None)
                    st.session_state.pop("_price_last_saved_payload", None)
                    st.session_state["confirm_clear"] = False
                    st.success("Stored prediction history cleared.")
                    st.rerun()
                except HistoryServiceError as exc:
                    st.error(log_ui_error(
                        "Prediction History clear",
                        exc,
                        "⚠️ Database Error: Failed to clear history database. Please check application logs.",
                    ))
        with b2:
            if st.button("❌ Cancel", key="ph_clear_cancel"):
                st.session_state["confirm_clear"] = False
                st.rerun()
