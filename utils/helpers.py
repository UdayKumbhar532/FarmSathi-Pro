"""
FarmSathi Pro – General Helpers
Loads all modular stylesheets, JS interactive script, provides visual helper functions & branding
"""
from __future__ import annotations
import streamlit as st
import pathlib


def load_css() -> None:
    """Inject all modular CSS stylesheets and client interaction scripts into Streamlit."""
    styles_dir = pathlib.Path(__file__).parent.parent / "assets" / "styles"
    scripts_dir = pathlib.Path(__file__).parent.parent / "assets" / "scripts"

    css_files = [
        "main.css",
        "layout.css",
        "components.css",
        "dashboard.css",
        "forms.css",
        "responsive.css",
    ]
    combined_css = []
    for fname in css_files:
        fpath = styles_dir / fname
        if fpath.exists():
            with open(fpath, "r", encoding="utf-8") as f:
                combined_css.append(f"/* === {fname} === */\n" + f.read())

    if combined_css:
        st.markdown(f"<style>{''.join(combined_css)}</style>", unsafe_allow_html=True)

    # Load interactive JavaScript if present
    js_path = scripts_dir / "interactions.js"
    if js_path.exists():
        with open(js_path, "r", encoding="utf-8") as f:
            js_content = f.read()
        st.markdown(f"<script>{js_content}</script>", unsafe_allow_html=True)


def demo_banner(message: str = "⚠️ Demo Data – This result is for frontend demonstration only. Real predictions will be available after Phase 2 backend integration.") -> None:
    """Render a clearly visible demo-data warning banner."""
    st.markdown(
        f"""<div class="fs-demo-banner">
        <span>⚠️</span>
        <div>{message}</div>
        </div>""",
        unsafe_allow_html=True,
    )


def page_header(icon: str, title: str, subtitle: str) -> None:
    """Render a consistent page header."""
    st.markdown(
        f"""<div style="margin-bottom: 1.4rem;">
        <div class="fs-page-header-title">{icon} {title}</div>
        <p class="fs-page-header-sub">{subtitle}</p>
        </div>""",
        unsafe_allow_html=True,
    )


def section_title(title: str) -> None:
    """Render a section heading with a green left accent bar."""
    st.markdown(f'<div class="fs-section-title">{title}</div>', unsafe_allow_html=True)


def badge(text: str, color: str = "green") -> str:
    """Return HTML for a status badge."""
    return f'<span class="fs-badge fs-badge-{color}">{text}</span>'


def info_panel(title: str, content: str) -> None:
    """Render an informational panel with green border accent."""
    st.markdown(
        f"""<div class="fs-info-panel">
        <h4>{title}</h4>
        <div>{content}</div>
        </div>""",
        unsafe_allow_html=True,
    )


def get_districts_for_state(state: str) -> list[str]:
    from utils.sample_data import DISTRICTS
    return DISTRICTS.get(state, ["(Select State first)"])


def get_markets_for_state(state: str) -> list[str]:
    from utils.sample_data import MARKETS
    return MARKETS.get(state, ["(Select State first)"])
