"""
FarmSathi Pro – Header Component (Top Navigation Bar)
Breadcrumbs, Page Meta, Notification pill, Language Selector & Profile Menu
"""
from __future__ import annotations
import streamlit as st
import datetime

PAGE_META: dict[str, dict] = {
    "Dashboard":             {"icon": "📊", "title": "Agricultural Intelligence Dashboard", "breadcrumb": "Dashboard", "desc": "Live overview of crop production, yield analytics and market trends"},
    "Crop_Yield_Prediction": {"icon": "🌾", "title": "Crop Yield Prediction",              "breadcrumb": "Yield Estimation", "desc": "Estimate expected crop production per hectare using agricultural inputs"},
    "Crop_Price_Prediction": {"icon": "💰", "title": "Crop Market Price Prediction",       "breadcrumb": "Price Forecasting", "desc": "Forecast mandi selling prices and evaluate 7-day price trajectories"},
    "Market_Insights":       {"icon": "📈", "title": "Agricultural Market Insights",       "breadcrumb": "Market Trends", "desc": "Explore wholesale market prices, modal rates and seasonal variations"},
    "Model_Analytics":       {"icon": "🤖", "title": "Machine Learning Model Analytics",   "breadcrumb": "Model Analytics", "desc": "Evaluate algorithm accuracy, compare regression models and view metrics"},
    "Prediction_History":    {"icon": "📋", "title": "Prediction History",                 "breadcrumb": "Records & Logs", "desc": "Review, filter and download previously computed yield and price estimates"},
    "Reports":               {"icon": "📄", "title": "Reports & Downloads",                "breadcrumb": "Export Reports", "desc": "Generate detailed agricultural intelligence summaries and CSV data"},
    "About_Project":         {"icon": "ℹ️",  "title": "About FarmSathi Pro",                "breadcrumb": "Project Overview", "desc": "Architecture, methodology, technology stack and academic documentation"},
}


def render_header() -> None:
    """Render top navigation bar with breadcrumbs and utility widgets."""
    page = st.session_state.get("current_page", "Dashboard")
    meta = PAGE_META.get(page, PAGE_META["Dashboard"])

    top_col1, top_col2 = st.columns([3.5, 1.8])

    with top_col1:
        st.markdown(
            f"""
            <div style="margin-bottom: 0.8rem;">
              <div class="fs-breadcrumb">
                <span>FarmSathi Pro</span>
                <span>/</span>
                <span class="active">{meta['breadcrumb']}</span>
              </div>
              <div class="fs-page-header-title">{meta['icon']} {meta['title']}</div>
              <div class="fs-page-header-sub">{meta['desc']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with top_col2:
        c_lang, c_notif = st.columns([1.5, 1])
        with c_lang:
            lang = st.selectbox(
                "Language Selector",
                ["🇬🇧 English", "🇮🇳 Hindi (Coming Soon)", "🇮🇳 Telugu (Coming Soon)"],
                label_visibility="collapsed",
                key="global_lang_selector",
            )
            if lang != "🇬🇧 English":
                st.caption("ℹ️ Interface currently in English.")
        with c_notif:
            st.markdown(
                """
                <div style="display: flex; align-items: center; justify-content: flex-end; gap: 0.5rem; height: 38px;">
                  <div style="background: #FFFFFF; border: 1px solid #E5E7EB; border-radius: 8px; padding: 0.45rem 0.65rem; font-size: 0.82rem; font-weight: 600; color: #166534; display: flex; align-items: center; gap: 0.35rem; box-shadow: 0 1px 2px rgba(0,0,0,0.05);" title="Active System Status">
                    <span style="display: inline-block; width: 7px; height: 7px; border-radius: 50%; background: #22C55E;"></span>
                    <span>Active</span>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown('<div style="height: 1px; background: #E5E7EB; margin: 0.4rem 0 1.25rem 0;"></div>', unsafe_allow_html=True)
