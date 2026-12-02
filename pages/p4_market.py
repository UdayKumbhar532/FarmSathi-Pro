"""
FarmSathi Pro – Page 4: Market Insights
Historical Agmarknet wholesale price analytics across the 9 approved commodities
(2015, 2020, 2025, and partial 2026 ending 2026-04-20).
"""
from __future__ import annotations

import datetime
import streamlit as st
import pandas as pd

from components.cards import stat_card
from components.charts import bar_chart, line_chart, grouped_bar_chart
from utils.helpers import section_title, info_panel, get_test_path_override, log_ui_error, sanitize_error_text
from services.market_service import (
    MarketDataError,
    get_market_filter_metadata,
    query_market_insights,
    invalidate_market_cache,
)

ALL_STATES = "All States"
ALL_DISTRICTS = "All Districts"
ALL_MANDIS = "All Mandis"

YEAR_PRESETS = {
    "All Observed Years (2015–2026)": None,
    "2026 (Jan 1 – Apr 20, Partial)": (datetime.date(2026, 1, 1), datetime.date(2026, 4, 20)),
    "2025 (Full Year)":               (datetime.date(2025, 1, 1), datetime.date(2025, 12, 31)),
    "2020 (Full Year)":               (datetime.date(2020, 1, 1), datetime.date(2020, 12, 31)),
    "2015 (Full Year)":               (datetime.date(2015, 1, 1), datetime.date(2015, 12, 31)),
    "Custom Date Range":              "CUSTOM",
}


def render() -> None:
    parquet_path = get_test_path_override("_market_parquet_path")

    st.info(
        "📈 **Historical Agmarknet Market Insights:** Displays observed wholesale trading rates "
        "(**₹/quintal**) across **9 approved commodities** for observed periods (**2015, 2020, 2025, "
        "and partial 2026 ending 2026-04-20**). These are historical observations, not ML future forecasts."
    )

    try:
        meta = get_market_filter_metadata(price_parquet_path=parquet_path)
    except MarketDataError as exc:
        st.error(log_ui_error(
            "Market Insights metadata load",
            exc,
            "⚠️ Market Dataset Error: Historical mandi price dataset is unavailable or invalid.",
        ))
        return
    except Exception as exc:
        st.error(log_ui_error(
            "Market Insights unexpected metadata error",
            exc,
            "⚠️ Unexpected Error loading Market Insights metadata. Please check application logs.",
        ))
        return

    # ── Filter Container (Cascading with "All" Options) ───────────
    with st.expander("🔍 Interactive Market Filters & Geographic Selection", expanded=True):
        f1, f2, f3, f4 = st.columns(4)
        with f1:
            state_options = [ALL_STATES] + meta["states"]
            state = st.selectbox("Select State", state_options, index=0, key="mi_state")

        with f2:
            if state == ALL_STATES:
                district_options = [ALL_DISTRICTS]
            else:
                district_options = [ALL_DISTRICTS] + meta["state_to_districts"].get(state, [])
            if st.session_state.get("mi_dist") not in district_options:
                st.session_state["mi_dist"] = ALL_DISTRICTS
            district = st.selectbox("Select District", district_options, key="mi_dist")

        with f3:
            if state == ALL_STATES:
                market_options = [ALL_MANDIS]
            elif district == ALL_DISTRICTS:
                market_options = [ALL_MANDIS] + meta["state_to_markets"].get(state, [])
            else:
                market_options = [ALL_MANDIS] + meta["state_district_to_markets"].get((state, district), [])

            if st.session_state.get("mi_mkt") not in market_options:
                st.session_state["mi_mkt"] = ALL_MANDIS
            market = st.selectbox(
                "Regulated Mandi (APMC)",
                market_options,
                key="mi_mkt",
                help="Market names are normalized across years while preserving State & District context.",
            )

        with f4:
            crop = st.selectbox("Commodity (9 Approved)", meta["commodities"], index=0, key="mi_crop")

        d0, d1, d2, d3 = st.columns([1.4, 1.0, 1.0, 0.7])
        with d0:
            preset = st.selectbox("Observed Year Scope", list(YEAR_PRESETS.keys()), index=0, key="mi_year_preset")

        preset_val = YEAR_PRESETS[preset]
        if preset_val is None:
            def_start, def_end = meta["date_min"], meta["date_max"]
        elif preset_val == "CUSTOM":
            def_start = st.session_state.get("mi_start", meta["date_min"])
            def_end = st.session_state.get("mi_end", meta["date_max"])
        else:
            def_start, def_end = preset_val

        # Initialize or update session_state cleanly without passing both value= and key=
        if preset_val != "CUSTOM":
            st.session_state["mi_start"] = def_start
            st.session_state["mi_end"] = def_end
        else:
            st.session_state.setdefault("mi_start", def_start)
            st.session_state.setdefault("mi_end", def_end)

        with d1:
            start_date = st.date_input("From Date", key="mi_start")
        with d2:
            end_date = st.date_input("To Date", key="mi_end")
        with d3:
            st.markdown("<div style='height:1.75rem;'></div>", unsafe_allow_html=True)
            if st.button("🔄 Refresh", key="mi_refresh_btn", width="stretch"):
                invalidate_market_cache()
                st.rerun()

    if start_date > end_date:
        st.error("⚠️ Invalid Date Range: 'From Date' cannot be later than 'To Date'.")
        return

    # ── Query Filtered Market Insights ────────────────────────────
    try:
        insights = query_market_insights(
            state=state,
            district=district,
            market=market,
            commodity=crop,
            start_date=start_date,
            end_date=end_date,
            price_parquet_path=parquet_path,
        )
    except ValueError as ve:
        st.error(f"⚠️ Filter Validation Error: {sanitize_error_text(ve)}")
        return
    except MarketDataError as exc:
        st.error(log_ui_error(
            "Market Insights query data error",
            exc,
            "⚠️ Market Dataset Error: Historical mandi price dataset is unavailable or invalid.",
        ))
        return
    except Exception as exc:
        st.error(log_ui_error(
            "Market Insights query unexpected error",
            exc,
            "⚠️ Error computing market insights. Please check application logs.",
        ))
        return

    kpis = insights["kpis"]

    # ── Summary KPI Cards ─────────────────────────────────────────
    k1, k2, k3, k4 = st.columns(4)
    if insights["has_data"]:
        with k1:
            stat_card(
                "📊",
                "Average Modal Price",
                f"₹{kpis['avg_modal_price']:,.2f}/qtl",
                f"Median: ₹{kpis['median_modal_price']:,.2f}/qtl",
                "forest",
            )
        with k2:
            stat_card(
                "📈",
                "Maximum Modal Price",
                f"₹{kpis['max_modal_price']:,.2f}/qtl",
                f"Observed max ({kpis['actual_date_min']}..{kpis['actual_date_max']})",
                "amber",
            )
        with k3:
            stat_card(
                "📉",
                "Minimum Modal Price",
                f"₹{kpis['min_modal_price']:,.2f}/qtl",
                "Lowest observed modal quote",
                "blue",
            )
        with k4:
            stat_card(
                "🏪",
                "Distinct Mandis Covered",
                f"{kpis['distinct_markets']:,} Mandis",
                f"{kpis['record_count']:,} price records ({kpis['distinct_states']} states)",
                "emerald",
            )
    else:
        with k1:
            stat_card("📊", "Average Modal Price", "—", "No matching records", "forest")
        with k2:
            stat_card("📈", "Maximum Modal Price", "—", "No matching records", "amber")
        with k3:
            stat_card("📉", "Minimum Modal Price", "—", "No matching records", "blue")
        with k4:
            stat_card("🏪", "Distinct Mandis Covered", "0 Mandis", "0 price records", "emerald")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Empty Filter State ────────────────────────────────────────
    if not insights["has_data"]:
        st.warning(
            f"📭 **No Historical Records Found:** Zero observations match `{crop}` in "
            f"`{market}, {district}, {state}` between `{start_date}` and `{end_date}`. "
            f"Note that the processed Agmarknet dataset covers **2015, 2020, 2025, and partial 2026 "
            f"(2026-01-01 to 2026-04-20)** only; missing dates are never interpolated as ₹0."
        )
        return

    if kpis["includes_partial_2026"]:
        st.caption(
            f"ℹ️ Showing historical observations from **{kpis['actual_date_min']}** to **{kpis['actual_date_max']}**. "
            f"Note: **2026 is partial-year data** (January 1 – April 20, 2026 only)."
        )

    # ── 5 Analytical Tabs ─────────────────────────────────────────
    tab_trends, tab_comp, tab_mkt, tab_freq, tab_seasonal = st.tabs([
        "📈 Price Trends",
        "🌾 Crop Comparison",
        "🏪 Market-wise Analysis",
        "📋 Reporting Activity",
        "📅 Seasonal Patterns",
    ])

    # ── Tab 1: Historical Price Trends (Observed Dates Only) ──────
    with tab_trends:
        section_title(f"Historical Modal Price Trends for {crop} ({market}, {state})")
        tdf = insights["price_trends_df"]
        fig_trend = line_chart(
            tdf,
            x="Period",
            y=["Min_Modal_Price", "Median_Modal_Price", "Mean_Modal_Price", "Max_Modal_Price"],
            title=f"Observed Wholesale Price Trend for {crop} (₹/quintal)",
            height=350,
        )
        st.plotly_chart(fig_trend, width="stretch")
        st.caption(
            "ℹ️ Plotted strictly across observed Arrival_Date periods (never filling gap years 2016–2019, "
            "2021–2024, or post-April 20, 2026 with ₹0)."
        )

    # ── Tab 2: Crop Comparison Across 9 Approved Commodities ──────
    with tab_comp:
        section_title("Wholesale Price Comparison Across 9 Approved Commodities")
        cdf = insights["crop_comparison_df"]
        fig_comp = grouped_bar_chart(
            cdf,
            x="Crop",
            y_cols=["Median_Modal_Price", "Mean_Modal_Price"],
            title=f"Observed Median vs Average Modal Price by Commodity ({state}, ₹/quintal)",
            height=360,
        )
        st.plotly_chart(fig_comp, width="stretch")

        cdf_disp = cdf.rename(columns={
            "Min_Modal_Price":    "Min Modal (₹/qtl)",
            "Median_Modal_Price": "Median Modal (₹/qtl)",
            "Mean_Modal_Price":   "Avg Modal (₹/qtl)",
            "Max_Modal_Price":    "Max Modal (₹/qtl)",
            "Records":            "Price Records",
        })
        st.dataframe(cdf_disp, width="stretch", hide_index=True)

    # ── Tab 3: Market-wise & State-wise Analysis ──────────────────
    with tab_mkt:
        section_title(f"Inter-Mandi & State-wise Price Summary for {crop}")
        mdf = insights["market_ranking_df"]
        top_mkts = mdf.head(15)
        fig_mkt = bar_chart(
            top_mkts,
            x="Market_Label",
            y="Median_Modal_Price",
            title=f"Top {len(top_mkts)} Mandis by Quote Count — Median Modal Price for {crop} (₹/quintal)",
            height=350,
        )
        st.plotly_chart(fig_mkt, width="stretch")

        m_col1, m_col2 = st.columns(2, gap="medium")
        with m_col1:
            st.markdown("**State-wise Market Summary**")
            sdf_disp = insights["state_summary_df"].rename(columns={
                "Distinct_Markets":   "Distinct Markets",
                "Records":            "Price Records",
                "Mean_Modal_Price":   "Avg Modal (₹/qtl)",
                "Median_Modal_Price": "Median Modal (₹/qtl)",
                "Min_Modal_Price":    "Min Modal (₹/qtl)",
                "Max_Modal_Price":    "Max Modal (₹/qtl)",
            })
            st.dataframe(sdf_disp, width="stretch", hide_index=True)

        with m_col2:
            st.markdown("**Normalized Mandi Ranking (Retaining State & District)**")
            mdf_disp = mdf[[
                "Market_Norm", "District", "State", "Observations", "Median_Modal_Price", "Mean_Modal_Price"
            ]].rename(columns={
                "Market_Norm":        "Normalized Market",
                "Observations":       "Price Records",
                "Median_Modal_Price": "Median Modal (₹/qtl)",
                "Mean_Modal_Price":   "Avg Modal (₹/qtl)",
            })
            st.dataframe(mdf_disp, width="stretch", hide_index=True)

    # ── Tab 4: Reporting Activity (Genuine Quote Counts Only) ─────
    with tab_freq:
        section_title(f"Observed Price Reporting Activity for {crop}")
        st.caption(
            "ℹ️ Note: The processed Agmarknet dataset contains daily price quotes without physical arrival "
            "tonnage (quintals). This view shows verified price observation counts and active reporting mandis."
        )
        fdf = insights["reporting_frequency_df"]
        fig_freq = grouped_bar_chart(
            fdf,
            x="Period",
            y_cols=["Price_Records", "Active_Markets"],
            title=f"Monthly Price Quote Records & Distinct Reporting Mandis for {crop}",
            height=340,
        )
        st.plotly_chart(fig_freq, width="stretch")

    # ── Tab 5: Seasonal & Quarterly Patterns ──────────────────────
    with tab_seasonal:
        section_title(f"Seasonal & Quarterly Modal Price Patterns for {crop} (₹/quintal)")
        s_col1, s_col2 = st.columns(2, gap="medium")
        with s_col1:
            seas_df = insights["seasonal_df"]
            fig_seas = grouped_bar_chart(
                seas_df,
                x="Season",
                y_cols=["Median_Modal_Price", "Mean_Modal_Price"],
                title=f"Agricultural Season Price Behavior (Kharif / Rabi / Zaid, ₹/qtl)",
                height=320,
            )
            st.plotly_chart(fig_seas, width="stretch")
        with s_col2:
            q_df = insights["quarterly_df"]
            fig_q = grouped_bar_chart(
                q_df,
                x="Quarter",
                y_cols=["Median_Modal_Price", "Mean_Modal_Price"],
                title=f"Quarterly Modal Price Distribution (₹/quintal)",
                height=320,
            )
            st.plotly_chart(fig_q, width="stretch")

        st.caption(
            "ℹ️ Season mapping: Kharif (Jun–Oct), Rabi (Nov–Mar), Zaid (Apr–May). "
            "In partial 2026 (Jan–Apr 20), only Q1 and partial Q2 (Rabi & April Zaid) are observed."
        )

    # ── Educational Info Panel ────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    info_panel(
        "📘 Understanding Historical Market Insights vs ML Forecasts",
        """
        <div style="font-size:0.88rem;line-height:1.6;">
          <ul style="margin:0;padding-left:1.2rem;">
            <li><b>Historical Observations Only:</b> All figures on this page are aggregated directly from verified Agmarknet records (2015, 2020, 2025, and Jan 1–Apr 20, 2026). For forward single-date predictions, use the <b>Crop Price Prediction</b> page.</li>
            <li><b>Modal vs Min/Max Rates (₹/quintal):</b> Modal Price reflects the dominant traded rate where maximum volume cleared; comparing Median against Mean guards against single-day extreme outliers.</li>
            <li><b>Distinct Markets vs Price Records:</b> Active market count measures unique (State, District, Normalized APMC) yards, whereas price records count total variety-grade-date quote entries.</li>
          </ul>
        </div>
        """,
    )
