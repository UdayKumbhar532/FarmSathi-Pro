"""
FarmSathi Pro – Main Application Entry Point
============================================
Run:  streamlit run app.py
Phase 4 – Full ML, SQLite History & Market Analytics Integration
"""
from __future__ import annotations
import streamlit as st

# ── Streamlit page config (must be first st call) ─────────────────
st.set_page_config(
    page_title="FarmSathi Pro",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help":     None,
        "Report a bug": None,
        "About":        "FarmSathi Pro – AI-Powered Agricultural Intelligence Platform · Phase 4",
    },
)

# ── Imports (after page config) ───────────────────────────────────
from utils.helpers      import load_css
from components.sidebar import render_sidebar
from components.header  import render_header

# ── Page imports (direct module imports, no __init__ indirection) ──
import pages.p1_dashboard as dashboard_page
import pages.p2_yield     as yield_page
import pages.p3_price     as price_page
import pages.p4_market    as market_page
import pages.p5_analytics as analytics_page
import pages.p6_history   as history_page
import pages.p7_reports   as reports_page
import pages.p8_about     as about_page

# ── Page router ───────────────────────────────────────────────────
PAGE_MAP = {
    "Dashboard":             dashboard_page,
    "Crop_Yield_Prediction": yield_page,
    "Crop_Price_Prediction": price_page,
    "Market_Insights":       market_page,
    "Model_Analytics":       analytics_page,
    "Prediction_History":    history_page,
    "Reports":               reports_page,
    "About_Project":         about_page,
}


def main() -> None:
    # Inject global CSS
    load_css()

    # Initialise session state
    if "current_page" not in st.session_state:
        st.session_state["current_page"] = "Dashboard"
    if "confirm_clear" not in st.session_state:
        st.session_state["confirm_clear"] = False

    # Render sidebar navigation
    render_sidebar()

    # Render top header
    render_header()

    # Route to the selected page
    page_key = st.session_state.get("current_page", "Dashboard")
    page_module = PAGE_MAP.get(page_key, dashboard_page)
    page_module.render()


if __name__ == "__main__":
    main()
