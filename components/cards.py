"""
FarmSathi Pro – Reusable Card Components
SaaS Stat Cards, Result Display Cards, Action Cards & Algorithm Performance Cards
"""
from __future__ import annotations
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
    delta_html = f'<div class="fs-stat-delta {delta_class}">{delta}</div>' if delta else ""
    st.markdown(
        f"""<div class="fs-stat-card">
        <div class="fs-stat-icon {icon_color}">{icon}</div>
        <div style="flex: 1; min-width: 0;">
          <div class="fs-stat-label">{label}</div>
          <div class="fs-stat-value">{value}</div>
          {delta_html}
        </div>
        </div>""",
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
            f'<span style="color:#64748B;font-size:0.86rem;font-weight:500;">{k}</span>'
            f'<span style="font-weight:700;font-size:0.88rem;color:#172B22;">{v}</span>'
            f'</div>'
            for k, v in details.items()
        )
        detail_html = f'<div style="margin-top:1.2rem;background:#FFFFFF;border:1px solid #E5E7EB;border-radius:10px;padding:0.75rem 1rem;">{rows}</div>'

    st.markdown(
        f"""<div class="fs-result-card">
        <div class="fs-result-title">{title}</div>
        <div style="display:flex;align-items:baseline;">
          <span class="fs-result-value">{value}</span>
          <span class="fs-result-unit">{unit}</span>
        </div>
        {detail_html}
        </div>""",
        unsafe_allow_html=True,
    )


def action_card_html(icon: str, title: str, desc: str) -> str:
    """Return HTML for a quick-action card."""
    return f"""<div class="fs-action-card">
    <div class="fs-action-icon">{icon}</div>
    <div class="fs-action-title">{title}</div>
    <div class="fs-action-desc">{desc}</div>
    </div>"""


def algo_card(name: str, mae: float, rmse: float, r2: float, is_best: bool = False) -> None:
    """Render an ML algorithm metric card."""
    best_badge = '<span class="fs-badge fs-badge-green" style="margin-left:0.4rem;">★ Best Model</span>' if is_best else ""
    border_style = "border: 2px solid #166534; box-shadow: 0 4px 14px rgba(22, 101, 52, 0.12);" if is_best else "border: 1px solid #E5E7EB;"
    st.markdown(
        f"""<div style="background:#FFFFFF;border-radius:12px;padding:1.25rem;{border_style}margin-bottom:0.75rem;">
        <div style="font-family:'Plus Jakarta Sans',sans-serif;font-size:0.98rem;font-weight:700;color:#172B22;margin-bottom:0.85rem;display:flex;align-items:center;justify-content:space-between;">
          <span>{name}</span>
          {best_badge}
        </div>
        <div style="display:flex;justify-content:space-between;padding:0.25rem 0;font-size:0.84rem;">
          <span style="color:#64748B;">MAE</span>
          <span style="font-weight:700;color:#172B22;">{mae}</span>
        </div>
        <div style="display:flex;justify-content:space-between;padding:0.25rem 0;font-size:0.84rem;">
          <span style="color:#64748B;">RMSE</span>
          <span style="font-weight:700;color:#172B22;">{rmse}</span>
        </div>
        <div style="display:flex;justify-content:space-between;padding:0.25rem 0;font-size:0.84rem;">
          <span style="color:#64748B;">R² Score</span>
          <span style="font-weight:700;color:#166534;">{r2}</span>
        </div>
        </div>""",
        unsafe_allow_html=True,
    )
