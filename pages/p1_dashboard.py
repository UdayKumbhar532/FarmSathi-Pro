"""
FarmSathi Pro – Page 1: Dashboard
Modern Agricultural SaaS Dashboard with KPIs, Charts, Recent Activity & Quick Actions
"""
from __future__ import annotations
import streamlit as st
import datetime
from components.cards  import metric_row, action_card_html
from components.charts import bar_chart, line_chart, grouped_bar_chart
from utils.helpers     import section_title, demo_banner
from utils.sample_data import (
    DASHBOARD_STATS, CROPS,
    get_crop_production_data,
    get_monthly_price_data,
    get_yield_comparison,
    get_prediction_history,
)


def render() -> None:
    today_str = datetime.date.today().strftime("%A, %d %B %Y")

    # ── SaaS Hero Welcome Banner ──────────────────────────────────
    st.markdown(
        f"""<div class="fs-hero-banner">
          <div class="fs-hero-date">📅 {today_str} · Kharif & Rabi Season</div>
          <div class="fs-hero-title">Welcome to FarmSathi Pro</div>
          <div class="fs-hero-subtitle">
            Your intelligent companion for smarter agricultural decisions — yield predictions, mandi price forecasting, and market intelligence in one unified platform.
          </div>
        </div>""",
        unsafe_allow_html=True,
    )

    demo_banner("⚠️ Demonstration Mode: Dashboard previews utilize standard agricultural benchmark datasets. Real-time predictions will connect in Phase 2.")

    # ── 4 Key Statistics Cards ────────────────────────────────────
    metric_row([
        {
            "icon": "📊",
            "label": "Total Predictions",
            "value": "836",
            "delta": "+18% from last month",
            "color": "forest",
        },
        {
            "icon": "🌾",
            "label": "Average Crop Yield",
            "value": "3.42 t/ha",
            "delta": "Across 15 key crops",
            "color": "emerald",
        },
        {
            "icon": "💰",
            "label": "Average Market Price",
            "value": "₹2,450/qtl",
            "delta": "APMC wholesale benchmark",
            "color": "amber",
        },
        {
            "icon": "🤖",
            "label": "Models Available",
            "value": "4 ML Models",
            "delta": "Linear, Tree, RF, XGB",
            "color": "blue",
        },
    ])

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Row 1: Crop Production & Yield Comparison ─────────────────
    col1, col2 = st.columns([1.1, 1], gap="medium")

    with col1:
        section_title("Crop Production Overview")
        prod_df = get_crop_production_data()
        fig1 = bar_chart(
            prod_df.head(8), x="Crop", y="Production_MT",
            title="Estimated National Crop Production (Metric Tonnes)",
            height=330,
        )
        st.plotly_chart(fig1, use_container_width=True)

    with col2:
        section_title("Crop Yield Comparison (t/ha)")
        yield_df = get_yield_comparison()
        fig2 = grouped_bar_chart(
            yield_df, x="Crop", y_cols=["Yield_T_Ha", "Target"],
            title="Actual vs National Target Yield Benchmark",
            height=330,
        )
        st.plotly_chart(fig2, use_container_width=True)

    # ── Row 2: Market Price Trends & Recent Activity ──────────────
    col3, col4 = st.columns([1.1, 1], gap="medium")

    with col3:
        section_title("Market Price Trends")
        price_crop = st.selectbox("Select Crop for Price History", CROPS[:8], key="dash_price_crop")
        price_df = get_monthly_price_data(price_crop)
        fig3 = line_chart(
            price_df, x="Month",
            y=["Min_Price", "Modal_Price", "Max_Price"],
            title=f"Monthly Price Trend for {price_crop} (₹/quintal)",
            height=310,
        )
        st.plotly_chart(fig3, use_container_width=True)

    with col4:
        section_title("Recent Prediction Activity")
        hist = get_prediction_history().head(5)
        for _, row in hist.iterrows():
            badge_color = "green" if row["Type"] == "Yield" else "blue"
            st.markdown(
                f"""<div class="fs-activity-item">
                  <div>
                    <div style="display:flex;align-items:center;gap:0.4rem;">
                      <span class="fs-badge fs-badge-{badge_color}">{row['Type']}</span>
                      <span class="fs-activity-title">{row['Crop']}</span>
                    </div>
                    <div class="fs-activity-sub">📍 {row['Location']}</div>
                  </div>
                  <div>
                    <div class="fs-activity-result">{row['Result']}</div>
                    <div class="fs-activity-date">📅 {row['Date']}</div>
                  </div>
                </div>""",
                unsafe_allow_html=True,
            )

    # ── Quick Action Cards ────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    section_title("Quick Actions")

    ac1, ac2, ac3, ac4 = st.columns(4, gap="small")
    quick_actions = [
        ("🌾", "Predict Crop Yield",     "Estimate productivity from soil & rainfall inputs", "Crop_Yield_Prediction"),
        ("💰", "Predict Crop Price",     "Forecast wholesale mandi modal rates for 7 days",   "Crop_Price_Prediction"),
        ("📈", "Explore Market Insights","Compare mandis, seasonal rates & price spreads",    "Market_Insights"),
        ("🤖", "View Model Analytics",   "Evaluate MAE, RMSE & R² of ML algorithms",         "Model_Analytics"),
    ]
    for col, (icon, title, desc, page_key) in zip([ac1, ac2, ac3, ac4], quick_actions):
        with col:
            st.markdown(action_card_html(icon, title, desc), unsafe_allow_html=True)
            if st.button(f"Launch {title} →", key=f"qa_{page_key}", use_container_width=True):
                st.session_state["current_page"] = page_key
                st.rerun()

    # ── Popular Crops & Seasonal Information ──────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    section_title("Popular Crops & Seasonal Information")
    s1, s2, s3 = st.columns(3, gap="medium")
    seasons_info = [
        ("☀️", "Kharif Season (Monsoon)",  "June – October", "Rice, Cotton, Maize, Bajra, Groundnut, Soybean", "High moisture requirement, monsoon dependent crops"),
        ("❄️", "Rabi Season (Winter)",    "November – March", "Wheat, Mustard, Barley, Chickpea, Potato", "Temperate conditions, canal and tube-well irrigation"),
        ("🌸", "Zaid Season (Summer)",    "March – June",   "Watermelon, Cucumber, Muskmelon, Moong Dal", "Warm weather crops grown between major harvest windows"),
    ]
    for col, (icon, season, period, crops, note) in zip([s1, s2, s3], seasons_info):
        with col:
            st.markdown(
                f"""<div class="fs-card" style="height:100%;">
                  <div style="font-size:1.8rem;margin-bottom:0.4rem;">{icon}</div>
                  <div style="font-family:'Plus Jakarta Sans',sans-serif;font-weight:700;font-size:1.05rem;color:#14532D;">{season}</div>
                  <div style="font-size:0.8rem;color:#166534;font-weight:600;margin:0.2rem 0 0.5rem;">🗓️ {period}</div>
                  <div style="font-size:0.86rem;color:#172B22;font-weight:500;margin-bottom:0.4rem;"><b>Crops:</b> {crops}</div>
                  <div style="font-size:0.75rem;color:#64748B;">{note}</div>
                </div>""",
                unsafe_allow_html=True,
            )
