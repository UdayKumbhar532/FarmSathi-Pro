"""
FarmSathi Pro – Formatting Utilities
"""
from __future__ import annotations


def fmt_inr(value: float, unit: str = "₹") -> str:
    """Format a number as Indian currency string."""
    if value >= 1_00_00_000:
        return f"{unit}{value/1_00_00_000:.2f} Cr"
    elif value >= 1_00_000:
        return f"{unit}{value/1_00_000:.2f} L"
    elif value >= 1_000:
        return f"{unit}{value:,.0f}"
    return f"{unit}{value:.2f}"


def fmt_number(value: float, decimals: int = 2) -> str:
    """Format a number with Indian comma notation."""
    if value >= 1_00_000:
        return f"{value/1_00_000:.{decimals}f} L"
    return f"{value:,.{decimals}f}"


def fmt_yield(value: float) -> str:
    """Format yield value."""
    return f"{value:.2f} t/ha"


def fmt_price(value: float) -> str:
    """Format price in ₹/quintal."""
    return f"₹{value:,.0f}/qtl"


def delta_arrow(current: float, previous: float) -> str:
    """Return ▲/▼ arrow based on change direction."""
    diff = current - previous
    pct  = abs(diff / previous * 100) if previous else 0
    if diff > 0:
        return f"▲ {pct:.1f}% from last month"
    elif diff < 0:
        return f"▼ {pct:.1f}% from last month"
    return "No change from last month"
