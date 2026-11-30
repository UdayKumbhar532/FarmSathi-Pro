"""
FarmSathi Pro – Sidebar Component
Modern agricultural SaaS navigation with branding, active page indicator & user profile
"""
from __future__ import annotations
import streamlit as st

NAV_ITEMS = [
    ("📊", "Dashboard",             "Dashboard"),
    ("🌾", "Crop Yield Prediction", "Crop_Yield_Prediction"),
    ("💰", "Crop Price Prediction", "Crop_Price_Prediction"),
    ("📈", "Market Insights",       "Market_Insights"),
    ("🤖", "Model Analytics",       "Model_Analytics"),
    ("📋", "Prediction History",    "Prediction_History"),
    ("📄", "Reports & Downloads",   "Reports"),
    ("ℹ️", "About Project",         "About_Project"),
]

APP_VERSION = "v1.2.0 · Phase 1 (Frontend)"


def render_sidebar() -> None:
    """Render the full FarmSathi Pro sidebar with SaaS aesthetics."""
    with st.sidebar:
        # ── Logo / Brand Section ───────────────────────
        st.markdown(
            """
            <div style="text-align: left; padding: 1.25rem 0.5rem 1rem 0.5rem;">
              <div style="display: flex; align-items: center; gap: 0.65rem; margin-bottom: 0.35rem;">
                <div style="background: rgba(34, 197, 94, 0.2); width: 42px; height: 42px; border-radius: 10px; display: flex; align-items: center; justify-content: center; font-size: 1.6rem; border: 1px solid rgba(134, 239, 172, 0.4);">
                  🌿
                </div>
                <div>
                  <div style="font-family: 'Plus Jakarta Sans', sans-serif; font-size: 1.35rem; font-weight: 800; color: #FFFFFF; letter-spacing: -0.02em; line-height: 1.1;">
                    FarmSathi <span style="color: #4ADE80; font-weight: 800;">Pro</span>
                  </div>
                  <div style="font-size: 0.72rem; color: #86EFAC; font-weight: 500; letter-spacing: 0.02em;">
                    Smart Agriculture Intelligence
                  </div>
                </div>
              </div>
            </div>
            <div style="height: 1px; background: rgba(255, 255, 255, 0.1); margin: 0.4rem 0 1rem 0;"></div>
            """,
            unsafe_allow_html=True,
        )

        # ── Navigation Label ───────────────────────────
        st.markdown(
            '<div style="font-size: 0.68rem; font-weight: 700; color: #86EFAC; letter-spacing: 0.08em; text-transform: uppercase; padding: 0 0.5rem 0.45rem;">MAIN NAVIGATION</div>',
            unsafe_allow_html=True,
        )

        current = st.session_state.get("current_page", "Dashboard")

        # ── Navigation Items ───────────────────────────
        for icon, label, key in NAV_ITEMS:
            is_active = (current == key)
            
            # Button styling via container or inline marker
            prefix = "● " if is_active else ""
            button_label = f"{icon}  {label}"

            if st.button(
                button_label,
                key=f"nav_{key}",
                use_container_width=True,
            ):
                st.session_state["current_page"] = key
                st.rerun()

            # Dynamic active style injection for the button
            if is_active:
                st.markdown(
                    f"""<style>
                    div[data-testid="stSidebar"] div[data-testid="stButton"]:has(button[key="nav_{key}"]) > button {{
                        background: linear-gradient(90deg, rgba(34, 197, 94, 0.28) 0%, rgba(34, 197, 94, 0.1) 100%) !important;
                        border-left: 4px solid #4ADE80 !important;
                        border-top: 1px solid rgba(255,255,255,0.12) !important;
                        border-right: 1px solid rgba(255,255,255,0.08) !important;
                        border-bottom: 1px solid rgba(255,255,255,0.08) !important;
                        color: #FFFFFF !important;
                        font-weight: 700 !important;
                        box-shadow: 0 2px 8px rgba(0,0,0,0.15) !important;
                    }}
                    </style>""",
                    unsafe_allow_html=True,
                )

        # ── Divider ───────────────────────────────────
        st.markdown(
            '<div style="height: 1px; background: rgba(255, 255, 255, 0.1); margin: 1.25rem 0 0.9rem 0;"></div>',
            unsafe_allow_html=True,
        )

        # ── User Profile Section at Bottom ────────────
        st.markdown(
            """
            <div style="background: rgba(0, 0, 0, 0.2); border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 10px; padding: 0.75rem 0.85rem; margin-bottom: 0.85rem; display: flex; align-items: center; gap: 0.65rem;">
              <div style="background: #166534; width: 36px; height: 36px; border-radius: 50%; display: flex; align-items: center; justify-content: center; font-size: 1.1rem; border: 1.5px solid #4ADE80;">
                👨‍🌾
              </div>
              <div style="flex: 1; min-width: 0;">
                <div style="font-size: 0.82rem; font-weight: 700; color: #FFFFFF; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;">
                  Kisan Mitra
                </div>
                <div style="font-size: 0.7rem; color: #86EFAC; display: flex; align-items: center; gap: 0.25rem;">
                  <span style="display: inline-block; width: 6px; height: 6px; border-radius: 50%; background: #4ADE80;"></span>
                  Verified Farmer
                </div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # ── Version Label ─────────────────────────────
        st.markdown(
            f'<div style="font-size: 0.68rem; color: #A7F3D0; text-align: center; font-weight: 500; opacity: 0.85;">{APP_VERSION}</div>',
            unsafe_allow_html=True,
        )
