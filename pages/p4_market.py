"""
FarmSathi Pro – Page 4: Market Insights
Comprehensive agricultural market analytics, price comparisons, arrivals & seasonal dynamics
"""
from __future__ import annotations
import streamlit as st
import datetime
import pandas as pd
from components.charts import (
    bar_chart, line_chart, grouped_bar_chart,
)
from components.cards  import stat_card
from utils.helpers     import section_title, demo_banner, info_panel, get_districts_for_state, get_markets_for_state
from utils.sample_data import (
    CROPS, STATES,
    get_monthly_price_data,
    get_market_arrivals_data,
    get_crop_price_comparison,
)


def render() -> None:
    demo_banner("⚠️ Demonstration Mode: Market metrics reflect aggregated Agmarknet historical trends. Real-time daily mandi feeds will connect in Phase 2.")

    # ── Filter Container ──────────────────────────────────────────
    with st.expander("🔍 Interactive Market Filters & Geographic Selection", expanded=True):
        f1, f2, f3, f4 = st.columns(4)
        with f1:
            state = st.selectbox("Select State", STATES, index=0, key="mi_state")
        with f2:
            districts = get_districts_for_state(state)
            district = st.selectbox("Select District", districts, index=0, key="mi_dist")
        with f3:
            markets = get_markets_for_state(state)
            market = st.selectbox("Regulated Mandi (APMC)", markets, index=0, key="mi_mkt")
        with f4:
            crop = st.selectbox("Commodity", CROPS, index=0, key="mi_crop")

        d1, d2 = st.columns(2)
        with d1:
            start_date = st.date_input("From Date", value=datetime.date(2026, 1, 1), key="mi_start")
        with d2:
            end_date = st.date_input("To Date", value=datetime.date.today(), key="mi_end")

    # ── Summary KPI Cards ─────────────────────────────────────────
    comp_df = get_crop_price_comparison()
    crop_row = comp_df[comp_df["Crop"] == crop]
    if crop_row.empty:
        modal_val = 2100; min_p = 1800; max_p = 2400
    else:
        modal_val = int(crop_row["Modal_Price"].values[0])
        min_p = int(crop_row["Min_Price"].values[0])
        max_p = int(crop_row["Max_Price"].values[0])

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        stat_card("📊", "Average Modal Price", f"₹{modal_val:,}/qtl", "Benchmark rate", "forest")
    with k2:
        stat_card("📈", "Highest Modal Price", f"₹{max_p:,}/qtl", "Peak season rate", "amber")
    with k3:
        stat_card("📉", "Lowest Modal Price", f"₹{min_p:,}/qtl", "Harvest floor rate", "blue")
    with k4:
        stat_card("🚚", "Total Mandi Arrivals", "14,850 Quintals", "Monthly supply volume", "emerald")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Analytical Tabs ───────────────────────────────────────────
    tab_trends, tab_comp, tab_mkt, tab_arr, tab_seasonal = st.tabs([
        "📈 Price Trends",
        "🌾 Crop Comparison",
        "🏪 Market-wise Analysis",
        "🚚 Supply & Arrivals",
        "📅 Seasonal Patterns",
    ])

    # ── Tab 1: Price Trends
    with tab_trends:
        section_title(f"Historical Price Trends for {crop} ({market})")
        price_df = get_monthly_price_data(crop)
        fig_trend = line_chart(
            price_df, x="Month",
            y=["Min_Price", "Modal_Price", "Max_Price"],
            title=f"12-Month Price Spectrum for {crop} in {market} (₹/quintal)",
            height=340,
        )
        st.plotly_chart(fig_trend, use_container_width=True)

    # ── Tab 2: Crop Comparison
    with tab_comp:
        section_title("Wholesale Price Comparison across Major Crops")
        fig_comp = grouped_bar_chart(
            comp_df, x="Crop",
            y_cols=["Min_Price", "Modal_Price", "Max_Price"],
            title="Modal, Minimum & Maximum Trading Prices across Commodities (₹/qtl)",
            height=360,
        )
        st.plotly_chart(fig_comp, use_container_width=True)

    # ── Tab 3: Market-wise Comparison
    with tab_mkt:
        section_title(f"Inter-Mandi Price Comparison for {crop}")
        mkt_comp_df = pd.DataFrame({
            "Market": ["Lasalgaon APMC", "Pune Mandi", "Nashik APMC", "Azadpur Mandi", "Vashi APMC"],
            "Modal_Price": [modal_val, int(modal_val * 1.04), int(modal_val * 0.98), int(modal_val * 1.08), int(modal_val * 1.02)],
        })
        fig_mkt = bar_chart(
            mkt_comp_df, x="Market", y="Modal_Price",
            title=f"Regional Mandi Modal Prices for {crop} (₹/qtl)",
            height=320,
        )
        st.plotly_chart(fig_mkt, use_container_width=True)

    # ── Tab 4: Supply & Arrivals
    with tab_arr:
        section_title("Mandi Supply Arrivals Volume (Quintals)")
        arr_df = get_market_arrivals_data()
        fig_arr = bar_chart(
            arr_df, x="Month", y="Arrivals",
            title="Monthly Commodity Arrivals at Regulated Wholesale Markets",
            height=320,
        )
        st.plotly_chart(fig_arr, use_container_width=True)

    # ── Tab 5: Seasonal Patterns
    with tab_seasonal:
        section_title("Quarterly Seasonal Price Dynamics")
        seasonal_df = pd.DataFrame({
            "Quarter": ["Q1 (Jan–Mar)", "Q2 (Apr–Jun)", "Q3 (Jul–Sep)", "Q4 (Oct–Dec)"],
            "Avg_Price": [modal_val, int(modal_val * 0.93), int(modal_val * 0.88), int(modal_val * 1.07)],
            "Season_Name": ["Post-Kharif Harvest", "Zaid & Summer Sowing", "Monsoon Peak", "Kharif Arrivals Window"],
        })
        fig_season = bar_chart(
            seasonal_df, x="Quarter", y="Avg_Price",
            title=f"Quarterly Average Price Behavior for {crop} (₹/qtl)",
            height=320,
        )
        st.plotly_chart(fig_season, use_container_width=True)

    # ── Educational Info Panel ────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    info_panel(
        "📘 Understanding Agricultural Market Insights",
        """
        <div style="font-size:0.88rem;line-height:1.6;">
          <ul style="margin:0;padding-left:1.2rem;">
            <li><b>Supply-Demand Inverse Relationship</b>: During peak harvest months (e.g., October–November for Kharif crops), high market arrivals frequently depress modal prices. Staggered selling or access to warehouse receipts can help farmers capture higher off-season returns.</li>
            <li><b>Inter-Mandi Arbitrage</b>: Discrepancies between district and terminal city mandis (like Azadpur or Vashi) can offer price differentials of 5–15%, making transportation logistics an important consideration for commercial growers.</li>
            <li><b>Minimum Support Price (MSP)</b>: Serves as a vital government safety floor price benchmark to safeguard farmer remuneration against severe price crashes.</li>
          </ul>
        </div>
        """,
    )
