"""
FarmSathi Pro – Page 6: Prediction History
View, filter, search & export previous crop yield and market price predictions
"""
from __future__ import annotations
import io
import streamlit as st
import pandas as pd
from utils.helpers     import section_title, demo_banner
from utils.sample_data import get_prediction_history, CROPS
from components.cards  import stat_card


def render() -> None:
    demo_banner("⚠️ Demonstration Records: History is stored in active session state for this session. Persistent SQLite storage connects in Phase 2.")

    # ── Initialize session history if not present ─────────────────
    if "ph_history" not in st.session_state:
        st.session_state["ph_history"] = get_prediction_history()

    df = st.session_state["ph_history"].copy()

    # ── Summary KPI Cards ─────────────────────────────────────────
    total_records = len(st.session_state["ph_history"])
    yield_cnt     = len(st.session_state["ph_history"][st.session_state["ph_history"]["Type"] == "Yield"])
    price_cnt     = len(st.session_state["ph_history"][st.session_state["ph_history"]["Type"] == "Price"])

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        stat_card("📋", "Total History Records", str(total_records), "Session records", "forest")
    with k2:
        stat_card("🌾", "Yield Predictions", str(yield_cnt), "Agronomical estimates", "emerald")
    with k3:
        stat_card("💰", "Price Predictions", str(price_cnt), "Mandi forecasts", "amber")
    with k4:
        stat_card("⚡", "Predictive Engine", "ML Ensembles", "Scikit-Learn + XGBoost", "blue")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Filter Container ──────────────────────────────────────────
    with st.expander("🔍 Search & Filter Historical Predictions", expanded=True):
        s1, s2, s3 = st.columns([1.5, 1, 1])
        with s1:
            search_query = st.text_input("Search by Crop or Location", placeholder="e.g. Rice, Wheat, Guntur, Nashik")
        with s2:
            filter_type = st.selectbox("Prediction Category", ["All", "Yield", "Price"])
        with s3:
            filter_crop = st.selectbox("Crop Commodity", ["All"] + CROPS)

    # Apply search & filter logic
    if search_query:
        mask = (
            df["Crop"].str.contains(search_query, case=False, na=False) |
            df["Location"].str.contains(search_query, case=False, na=False) |
            df["ID"].str.contains(search_query, case=False, na=False)
        )
        df = df[mask]
    if filter_type != "All":
        df = df[df["Type"] == filter_type]
    if filter_crop != "All":
        df = df[df["Crop"] == filter_crop]

    # ── Tabs for Table Views ──────────────────────────────────────
    tab_all, tab_yield, tab_price = st.tabs([
        f"All Predictions ({len(df)})",
        f"Yield Records Only ({len(df[df['Type'] == 'Yield'])})",
        f"Price Records Only ({len(df[df['Type'] == 'Price'])})",
    ])

    def render_data_table(data_subset: pd.DataFrame, key_suffix: str) -> None:
        if data_subset.empty:
            st.info("No prediction records match the chosen search criteria.")
            return

        display_df = data_subset.copy()
        display_df.index = range(1, len(display_df) + 1)

        st.dataframe(
            display_df,
            use_container_width=True,
            column_config={
                "ID":       st.column_config.TextColumn("Prediction ID", width=100),
                "Type":     st.column_config.TextColumn("Category", width=85),
                "Crop":     st.column_config.TextColumn("Crop Commodity", width=110),
                "Location": st.column_config.TextColumn("District / Mandi", width=180),
                "Result":   st.column_config.TextColumn("Predicted Output", width=130),
                "Date":     st.column_config.DateColumn("Date Generated", width=110),
                "Status":   st.column_config.TextColumn("Pipeline Status", width=100),
            },
            hide_index=False,
            key=f"history_table_{key_suffix}",
        )

        # Export CSV Button
        csv_buffer = io.StringIO()
        data_subset.to_csv(csv_buffer, index=False)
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
        render_data_table(df[df["Type"] == "Yield"], "yield")

    with tab_price:
        render_data_table(df[df["Type"] == "Price"], "price")

    # ── Clear History Action ──────────────────────────────────────
    st.markdown("---")
    section_title("History Storage Management")

    if st.button("🗑️ Clear Demo History Records", type="secondary"):
        st.session_state["confirm_clear"] = True

    if st.session_state.get("confirm_clear"):
        st.warning("⚠️ Are you sure you want to reset all temporary demonstration records in this session?")
        b1, b2, b3 = st.columns([1, 1, 3])
        with b1:
            if st.button("✅ Yes, Clear All", type="primary"):
                st.session_state["ph_history"] = pd.DataFrame(
                    columns=["ID", "Type", "Crop", "Location", "Result", "Date", "Status"]
                )
                st.session_state["confirm_clear"] = False
                st.success("Session history reset.")
                st.rerun()
        with b2:
            if st.button("❌ Cancel"):
                st.session_state["confirm_clear"] = False
                st.rerun()
