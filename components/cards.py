"""
FarmSathi Pro – Reusable Card Components
SaaS Stat Cards, Result Display Cards, Action Cards & Algorithm Performance Cards
"""
from __future__ import annotations
import html
import streamlit as st


def stat_card(
    icon: str,
    label: str,
    value: str,
    delta: str = "",
    icon_color: str = "forest",
) -> None:
    """Render a modern SaaS stat card."""
    delta_class = "up" if ("+" in delta or "▲" in delta or "Demo" not in delta) else "neutral"
    safe_delta = html.escape(str(delta), quote=True)
    delta_html = f'<div class="fs-stat-delta {delta_class}">{safe_delta}</div>' if delta else ""
    safe_icon = html.escape(str(icon), quote=True)
    safe_label = html.escape(str(label), quote=True)
    safe_value = html.escape(str(value), quote=True)
    safe_color = html.escape(str(icon_color), quote=True)
    st.markdown(
        "".join([
            '<div class="fs-stat-card">',
            f'<div class="fs-stat-icon {safe_color}">{safe_icon}</div>',
            '<div style="flex: 1; min-width: 0;">',
            f'<div class="fs-stat-label">{safe_label}</div>',
            f'<div class="fs-stat-value">{safe_value}</div>',
            delta_html,
            "</div>",
            "</div>",
        ]),
        unsafe_allow_html=True,
    )


def metric_row(metrics: list[dict]) -> None:
    """Render a horizontal row of metrics.
    Each dict: {icon, label, value, delta, color}
    """
    cols = st.columns(len(metrics))
    for col, m in zip(cols, metrics):
        with col:
            stat_card(
                icon=m.get("icon", "📌"),
                label=m.get("label", ""),
                value=str(m.get("value", "")),
                delta=m.get("delta", ""),
                icon_color=m.get("color", "forest"),
            )


def result_card(title: str, value: str, unit: str = "", details: dict | None = None) -> None:
    """Render a prominent prediction result card."""
    detail_html = ""
    if details:
        rows = "".join(
            f'<div style="display:flex;justify-content:space-between;align-items:center;padding:0.45rem 0;'
            f'border-bottom:1px solid #E5E7EB;">'
            f'<span style="color:#64748B;font-size:0.86rem;font-weight:500;">{html.escape(str(k), quote=True)}</span>'
            f'<span style="font-weight:700;font-size:0.88rem;color:#172B22;">{html.escape(str(v), quote=True)}</span>'
            f'</div>'
            for k, v in details.items()
        )
        detail_html = f'<div style="margin-top:1.2rem;background:#FFFFFF;border:1px solid #E5E7EB;border-radius:10px;padding:0.75rem 1rem;">{rows}</div>'

    safe_title = html.escape(str(title), quote=True)
    safe_value = html.escape(str(value), quote=True)
    safe_unit = html.escape(str(unit), quote=True)
    st.markdown(
        "".join([
            '<div class="fs-result-card">',
            f'<div class="fs-result-title">{safe_title}</div>',
            '<div style="display:flex;align-items:baseline;">',
            f'<span class="fs-result-value">{safe_value}</span>',
            f'<span class="fs-result-unit">{safe_unit}</span>',
            "</div>",
            detail_html,
            "</div>",
        ]),
        unsafe_allow_html=True,
    )


def action_card_html(icon: str, title: str, desc: str) -> str:
    """Return HTML for a quick-action card."""
    return f"""<div class="fs-action-card">
    <div class="fs-action-icon">{html.escape(str(icon), quote=True)}</div>
    <div class="fs-action-title">{html.escape(str(title), quote=True)}</div>
    <div class="fs-action-desc">{html.escape(str(desc), quote=True)}</div>
    </div>"""


def algo_card(name: str, mae: float, rmse: float, r2: float, is_best: bool = False) -> None:
    """Render an ML algorithm metric card."""
    best_badge = '<span class="fs-badge fs-badge-green" style="margin-left:0.4rem;">★ Best Model</span>' if is_best else ""
    border_style = "border: 2px solid #166534; box-shadow: 0 4px 14px rgba(22, 101, 52, 0.12);" if is_best else "border: 1px solid #E5E7EB;"
    st.markdown(
        "".join([
            f'<div style="background:#FFFFFF;border-radius:12px;padding:1.25rem;{border_style}margin-bottom:0.75rem;">',
            '<div style="font-family:\'Plus Jakarta Sans\',sans-serif;font-size:0.98rem;font-weight:700;color:#172B22;margin-bottom:0.85rem;display:flex;align-items:center;justify-content:space-between;gap:0.4rem;flex-wrap:wrap;">',
            f"<span>{html.escape(str(name), quote=True)}</span>",
            best_badge,
            "</div>",
            '<div style="display:flex;justify-content:space-between;padding:0.25rem 0;font-size:0.84rem;">',
            '<span style="color:#64748B;">MAE</span>',
            f'<span style="font-weight:700;color:#172B22;">{html.escape(str(mae), quote=True)}</span>',
            "</div>",
            '<div style="display:flex;justify-content:space-between;padding:0.25rem 0;font-size:0.84rem;">',
            '<span style="color:#64748B;">RMSE</span>',
            f'<span style="font-weight:700;color:#172B22;">{html.escape(str(rmse), quote=True)}</span>',
            "</div>",
            '<div style="display:flex;justify-content:space-between;padding:0.25rem 0;font-size:0.84rem;">',
            '<span style="color:#64748B;">R² Score</span>',
            f'<span style="font-weight:700;color:#166534;">{html.escape(str(r2), quote=True)}</span>',
            "</div>",
            "</div>",
        ]),
        unsafe_allow_html=True,
    )
