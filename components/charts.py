"""
FarmSathi Pro – Reusable Chart Components
Plotly visualizations styled with the FarmSathi Pro design system
"""
from __future__ import annotations
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd

# ── Brand Colours ──────────────────────────────
PRIMARY_FOREST = "#14532D"
SECONDARY_GREEN = "#166534"
ACCENT_GREEN   = "#22C55E"
LIGHT_GREEN    = "#DCFCE7"
WARNING_AMBER  = "#F59E0B"
ERROR_ROSE     = "#E11D48"
SKY_BLUE       = "#0284C7"
PURPLE         = "#7C3AED"
TEXT_MAIN      = "#172B22"
TEXT_MUTED     = "#64748B"
BORDER_COLOR   = "#E5E7EB"

COLOR_SEQ = [
    PRIMARY_FOREST,
    ACCENT_GREEN,
    SKY_BLUE,
    WARNING_AMBER,
    PURPLE,
    "#0D9488",  # Teal
    "#EA580C",  # Orange
    "#4338CA",  # Indigo
]

CHART_LAYOUT = dict(
    font_family="'Plus Jakarta Sans', 'Inter', sans-serif",
    font_color=TEXT_MAIN,
    plot_bgcolor="rgba(0,0,0,0)",
    paper_bgcolor="rgba(0,0,0,0)",
    margin=dict(l=15, r=15, t=45, b=15),
    legend=dict(
        bgcolor="rgba(255,255,255,0.9)",
        bordercolor=BORDER_COLOR,
        borderwidth=1,
        font_size=11,
    ),
    hoverlabel=dict(
        bgcolor="#14532D",
        font_color="#FFFFFF",
        font_size=12,
        font_family="'Inter', sans-serif",
    ),
    xaxis=dict(
        gridcolor="#F1F5F9",
        linecolor=BORDER_COLOR,
        tickfont=dict(size=11, color=TEXT_MUTED),
    ),
    yaxis=dict(
        gridcolor="#F1F5F9",
        linecolor=BORDER_COLOR,
        tickfont=dict(size=11, color=TEXT_MUTED),
    ),
)


def bar_chart(
    df: pd.DataFrame,
    x: str, y: str,
    title: str = "",
    color_col: str | None = None,
    height: int = 340,
) -> go.Figure:
    fig = px.bar(
        df, x=x, y=y, title=title,
        color=color_col or y,
        color_continuous_scale=[[0, "#BBF7D0"], [0.5, "#22C55E"], [1, "#14532D"]],
        color_discrete_sequence=COLOR_SEQ,
        height=height,
    )
    fig.update_layout(**CHART_LAYOUT)
    fig.update_traces(
        marker_line_width=0,
        hovertemplate=f"<b>%{{x}}</b><br>{y}: %{{y}}<extra></extra>",
        marker=dict(cornerradius=6) if hasattr(go.Bar(), 'cornerradius') else dict(),
    )
    return fig


def line_chart(
    df: pd.DataFrame,
    x: str, y: str | list[str],
    title: str = "",
    height: int = 340,
) -> go.Figure:
    if isinstance(y, str):
        fig = px.line(df, x=x, y=y, title=title, height=height,
                      color_discrete_sequence=[SECONDARY_GREEN])
        fig.update_traces(
            mode="lines+markers",
            line=dict(width=3, color=SECONDARY_GREEN),
            marker=dict(size=6, color=PRIMARY_FOREST),
        )
    else:
        fig = go.Figure()
        colours = [SECONDARY_GREEN, WARNING_AMBER, SKY_BLUE, PURPLE]
        for i, col in enumerate(y):
            fig.add_trace(go.Scatter(
                x=df[x], y=df[col], mode="lines+markers",
                name=col.replace("_", " "),
                line=dict(color=colours[i % len(colours)], width=2.5),
                marker=dict(size=5),
            ))
        fig.update_layout(title=title, height=height)
    fig.update_layout(**CHART_LAYOUT)
    return fig


def scatter_chart(
    df: pd.DataFrame,
    x: str, y: str,
    title: str = "",
    height: int = 350,
) -> go.Figure:
    fig = px.scatter(
        df, x=x, y=y, title=title, height=height,
        trendline="ols",
        color_discrete_sequence=[PRIMARY_FOREST],
    )
    fig.update_traces(marker=dict(size=7, opacity=0.75, color=SECONDARY_GREEN, line=dict(width=1, color="#FFFFFF")))
    fig.update_layout(**CHART_LAYOUT)
    
    # 45 degree reference line
    mn = min(df[x].min(), df[y].min())
    mx = max(df[x].max(), df[y].max())
    fig.add_shape(
        type="line", x0=mn, y0=mn, x1=mx, y1=mx,
        line=dict(color=WARNING_AMBER, dash="dash", width=2),
    )
    return fig


def residual_chart(
    df: pd.DataFrame,
    title: str = "Residual Analysis (Errors around 0)",
    height: int = 320,
) -> go.Figure:
    """Plot residuals (Actual - Predicted) to show error distribution."""
    residuals = df["Actual"] - df["Predicted"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["Actual"], y=residuals,
        mode="markers",
        marker=dict(size=6, color="#0284C7", opacity=0.75),
        name="Residuals",
    ))
    fig.add_shape(
        type="line", x0=df["Actual"].min(), y0=0, x1=df["Actual"].max(), y1=0,
        line=dict(color=ERROR_ROSE, dash="dash", width=2),
    )
    fig.update_layout(
        title=title, height=height,
        xaxis_title="Actual Value",
        yaxis_title="Residual (Actual - Predicted)",
        **CHART_LAYOUT
    )
    return fig


def grouped_bar_chart(
    df: pd.DataFrame,
    x: str, y_cols: list[str],
    title: str = "",
    height: int = 340,
) -> go.Figure:
    fig = go.Figure()
    colours = [PRIMARY_FOREST, ACCENT_GREEN, SKY_BLUE, WARNING_AMBER]
    for i, col in enumerate(y_cols):
        fig.add_trace(go.Bar(
            name=col.replace("_", " "), x=df[x], y=df[col],
            marker_color=colours[i % len(colours)],
        ))
    fig.update_layout(barmode="group", title=title, height=height, **CHART_LAYOUT)
    return fig


def model_comparison_bar(
    models: list[str], values: list[float],
    metric: str, height: int = 280, best_idx: int = -1,
) -> go.Figure:
    colours = [PRIMARY_FOREST if i == best_idx else "#94A3B8" for i in range(len(models))]
    fig = go.Figure(go.Bar(
        x=models, y=values, marker_color=colours,
        text=[f"{v:.3f}" if isinstance(v, float) and v < 10 else f"{v:,.1f}" for v in values],
        textposition="auto",
        textfont=dict(family="'Plus Jakarta Sans', sans-serif", weight="bold"),
    ))
    fig.update_layout(title=metric, height=height, **CHART_LAYOUT)
    return fig
