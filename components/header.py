"""
FarmSathi Pro – Header Component (Top Navigation & Menu Bar)
Breadcrumbs, Page Meta, Universal Accessible Top Menu Bar & Status
"""
from __future__ import annotations
import streamlit as st

PAGE_META: dict[str, dict] = {
    "Dashboard":             {"icon": "📊", "title": "Agricultural Intelligence Dashboard", "breadcrumb": "Dashboard", "desc": "Live overview of crop production, yield analytics and market trends"},
    "Crop_Yield_Prediction": {"icon": "🌾", "title": "Crop Yield Prediction",              "breadcrumb": "Yield Estimation", "desc": "Estimate expected crop production per hectare using agricultural inputs"},
    "Crop_Price_Prediction": {"icon": "💰", "title": "Crop Market Price Prediction",       "breadcrumb": "Price Forecasting", "desc": "Predict single-date wholesale mandi modal selling prices with APMC normalization"},
    "Market_Insights":       {"icon": "📈", "title": "Agricultural Market Insights",       "breadcrumb": "Market Trends", "desc": "Explore wholesale market prices, modal rates and seasonal variations"},
    "Model_Analytics":       {"icon": "🤖", "title": "Machine Learning Model Analytics",   "breadcrumb": "Model Analytics", "desc": "Evaluate algorithm accuracy, compare regression models and view metrics"},
    "Prediction_History":    {"icon": "📋", "title": "Prediction History",                 "breadcrumb": "Records & Logs", "desc": "Review, filter and download previously computed yield and price estimates"},
    "Reports":               {"icon": "📄", "title": "Reports & Downloads",                "breadcrumb": "Export Reports", "desc": "Generate detailed agricultural intelligence summaries and CSV data"},
    "About_Project":         {"icon": "ℹ️",  "title": "About FarmSathi Pro",                "breadcrumb": "Project Overview", "desc": "Architecture, methodology, technology stack and academic documentation"},
}

TOP_NAV_ITEMS = [
    ("📊", "Dashboard",        "Dashboard"),
    ("🌾", "Yield Prediction", "Crop_Yield_Prediction"),
    ("💰", "Price Prediction", "Crop_Price_Prediction"),
    ("📈", "Market Insights",  "Market_Insights"),
    ("🤖", "Model Analytics",  "Model_Analytics"),
    ("📋", "History",          "Prediction_History"),
    ("📄", "Reports",          "Reports"),
    ("ℹ️", "About Project",    "About_Project"),
]


def render_header() -> None:
    """Render top navigation bar with breadcrumbs and universal accessible menu bar."""
    current = st.session_state.get("current_page", "Dashboard")
    meta = PAGE_META.get(current, PAGE_META["Dashboard"])

    # ── Top Row: Header Info & Controls ───────────────────────────
    top_col1, top_col2 = st.columns([3.5, 1.8])

    with top_col1:
        st.markdown(
            f"""
            <div style="margin-bottom: 0.6rem;">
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
                    <span>System Active</span>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # ── Universal Top Navigation Menu Bar ─────────────────────────
    # Accessible from EVERY page, including Home Page (Dashboard)
    st.markdown(
        """
        <div class="fs-top-menubar-card">
          <div class="fs-top-menubar-title">🧭 NAVIGATION MENU BAR</div>
        """,
        unsafe_allow_html=True,
    )

    menu_cols = st.columns(8)
    for col, (icon, short_label, key) in zip(menu_cols, TOP_NAV_ITEMS):
        with col:
            is_active = (current == key)
            if st.button(
                f"{icon} {short_label}",
                key=f"top_menubar_{key}",
                type="primary" if is_active else "secondary",
                width="stretch",
            ):
                if not is_active:
                    st.session_state["current_page"] = key
                    st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)
