"""
FarmSathi Pro – Formatting & Export Utilities
"""
from __future__ import annotations

import re
from typing import Any
import pandas as pd

_CSV_FORMULA_START_CHARS = ("=", "+", "-", "@")
_LEADING_WS_OR_CTRL_RE = re.compile(r"^[\s\x00-\x1f]+")


def sanitize_csv_cell(value: Any) -> Any:
    """
    Neutralize spreadsheet formula injection in string CSV cells.

    Prepends a single quote (') when a string starts with '=', '+', '-', '@',
    or ASCII control/whitespace characters leading into one of those characters.
    Preserves numeric types (int, float), dates, None/NaN, and normal text.
    """
    if not isinstance(value, str) or not value:
        return value
    first = value[0]
    if first in _CSV_FORMULA_START_CHARS or ord(first) < 32:
        return "'" + value
    trimmed = _LEADING_WS_OR_CTRL_RE.sub("", value)
    if trimmed and trimmed[0] in _CSV_FORMULA_START_CHARS:
        return "'" + value
    return value


def sanitize_dataframe_for_csv(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return a copy of `df` with string cells sanitized for safe CSV export
    while keeping numeric columns and column headers untouched.
    """
    out = df.copy()
    for col in out.columns:
        dtype = out[col].dtype
        if pd.api.types.is_string_dtype(dtype) or pd.api.types.is_object_dtype(dtype):
            out[col] = out[col].map(sanitize_csv_cell)
    return out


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
