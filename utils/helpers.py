"""
FarmSathi Pro – General Helpers
Loads all modular stylesheets, JS interactive script, provides visual helper functions & branding
"""
from __future__ import annotations
import os
import re
import html
import logging
import pathlib
from typing import Optional
import streamlit as st

BASE_DIR = pathlib.Path(__file__).resolve().parent.parent
LOG_DIR = BASE_DIR / "logs"
LOG_FILE = LOG_DIR / "farmsathi.log"

TEST_MODE_ENV_VAR = "FARMSATHI_TEST_MODE"
ALLOWED_TEST_OVERRIDE_KEYS = frozenset({
    "_history_db_path",
    "_yield_parquet_path",
    "_price_parquet_path",
    "_market_parquet_path",
    "_yield_metrics_path",
    "_price_metrics_path",
    "_audit_json_path",
    "_yield_baseline_path",
    "_price_baseline_path",
})

_ABS_PATH_RE = re.compile(
    r"""(?:[A-Za-z]:\\[^\s'"]+|/(?:home|Users|tmp|var|app|etc|usr|opt)/[^\s'"]+)"""
)


def get_app_logger() -> logging.Logger:
    """Return shared FarmSathi application logger writing diagnostics to logs/farmsathi.log."""
    logger = logging.getLogger("farmsathi")
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
        try:
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            fh = logging.FileHandler(LOG_FILE, encoding="utf-8")
            fh.setFormatter(fmt)
            logger.addHandler(fh)
        except OSError:
            sh = logging.StreamHandler()
            sh.setFormatter(fmt)
            logger.addHandler(sh)
    return logger


def sanitize_error_text(message: object) -> str:
    """Redact local filesystem paths from user-facing validation or status text."""
    return _ABS_PATH_RE.sub("[redacted-path]", str(message))


def log_ui_error(context: str, exc: BaseException, user_message: str) -> str:
    """
    Log full internal exception details locally and return a safe, path-free
    error message for Streamlit UI display.
    """
    get_app_logger().error("%s failed: %s: %s", context, type(exc).__name__, exc, exc_info=exc)
    return user_message


def get_test_path_override(session_key: str) -> Optional[str]:
    """
    Return a session_state path override ONLY when explicit test configuration
    (`FARMSATHI_TEST_MODE=1`) is enabled. In production or standard local runs,
    test-only overrides in session_state are rejected and logged.
    """
    if session_key not in ALLOWED_TEST_OVERRIDE_KEYS:
        return None
    raw_val = st.session_state.get(session_key)
    if raw_val is None:
        return None
    if os.environ.get(TEST_MODE_ENV_VAR) != "1":
        get_app_logger().warning(
            "Blocked unauthorized session_state path override '%s' outside %s=1 mode.",
            session_key,
            TEST_MODE_ENV_VAR,
        )
        return None
    if not isinstance(raw_val, str):
        return None
    cleaned = raw_val.strip()
    if not cleaned or "\x00" in cleaned:
        return None
    return cleaned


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
        <div>{html.escape(str(message), quote=True)}</div>
        </div>""",
        unsafe_allow_html=True,
    )


def page_header(icon: str, title: str, subtitle: str) -> None:
    """Render a consistent page header."""
    st.markdown(
        f"""<div style="margin-bottom: 1.4rem;">
        <div class="fs-page-header-title">{html.escape(str(icon), quote=True)} {html.escape(str(title), quote=True)}</div>
        <p class="fs-page-header-sub">{html.escape(str(subtitle), quote=True)}</p>
        </div>""",
        unsafe_allow_html=True,
    )


def section_title(title: str) -> None:
    """Render a section heading with a green left accent bar."""
    st.markdown(f'<div class="fs-section-title">{html.escape(str(title), quote=True)}</div>', unsafe_allow_html=True)


def badge(text: str, color: str = "green") -> str:
    """Return HTML for a status badge."""
    return f'<span class="fs-badge fs-badge-{html.escape(str(color), quote=True)}">{html.escape(str(text), quote=True)}</span>'


def info_panel(title: str, content: str) -> None:
    """Render an informational panel with green border accent."""
    st.markdown(
        f"""<div class="fs-info-panel">
        <h4>{html.escape(str(title), quote=True)}</h4>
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
