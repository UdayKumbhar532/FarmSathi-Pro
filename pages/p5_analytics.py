"""
FarmSathi Pro – Page 5: Model Analytics
Machine Learning algorithm performance benchmark: Linear Regression, Decision Tree, Random Forest & XGBoost
"""
from __future__ import annotations
import streamlit as st
import pandas as pd
from components.cards  import algo_card
from components.charts import model_comparison_bar, scatter_chart, residual_chart
from utils.helpers     import section_title, demo_banner, info_panel
from utils.sample_data import (
    YIELD_MODEL_METRICS,
    PRICE_MODEL_METRICS,
    get_model_metrics_df,
    get_actual_vs_predicted,
)

MODELS = ["Linear Regression", "Decision Tree", "Random Forest", "XGBoost"]
BEST_YIELD = "XGBoost"
BEST_PRICE = "XGBoost"


def _render_model_section(metrics: dict, best: str, task: str, seed: int) -> None:
    """Render performance section for yield or price prediction models."""
    unit_label = "t/ha" if task == "yield" else "₹/qtl"

    # ── Algorithm Cards Grid ──────────────────────────────────────
    section_title("Algorithm Performance Evaluation Cards")
    cols = st.columns(4, gap="small")
    for col, model in zip(cols, MODELS):
        m = metrics[model]
        with col:
            algo_card(
                name=model,
                mae=m["MAE"],
                rmse=m["RMSE"],
                r2=m["R2"],
                is_best=(model == best),
            )

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Comparative Metric Bar Charts ─────────────────────────────
    section_title("Comparative Error Metrics & Goodness of Fit")
    mdf = get_model_metrics_df(metrics)
    best_idx = MODELS.index(best)

    c1, c2, c3 = st.columns(3, gap="small")
    with c1:
        fig_mae = model_comparison_bar(
            MODELS, mdf["MAE"].tolist(), f"MAE in {unit_label} (Lower is Better)",
            height=280, best_idx=best_idx,
        )
        st.plotly_chart(fig_mae, use_container_width=True)
    with c2:
        fig_rmse = model_comparison_bar(
            MODELS, mdf["RMSE"].tolist(), f"RMSE in {unit_label} (Lower is Better)",
            height=280, best_idx=best_idx,
        )
        st.plotly_chart(fig_rmse, use_container_width=True)
    with c3:
        fig_r2 = model_comparison_bar(
            MODELS, mdf["R²"].tolist(), "R² Score [0–1] (Higher is Better)",
            height=280, best_idx=best_idx,
        )
        st.plotly_chart(fig_r2, use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Scatter Plot & Residual Analysis ──────────────────────────
    section_title(f"Best Model Diagnostic Visualizations ({best})")
    avp_df = get_actual_vs_predicted(seed=seed, task=task)

    sc_col1, sc_col2 = st.columns([1.1, 1], gap="medium")
    with sc_col1:
        fig_scatter = scatter_chart(
            avp_df, x="Actual", y="Predicted",
            title=f"Actual vs Predicted Fit ({unit_label}) with 45° Ideal Line",
            height=340,
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

    with sc_col2:
        fig_res = residual_chart(
            avp_df,
            title=f"Residual Error Variance Distribution around Zero ({unit_label})",
            height=340,
        )
        st.plotly_chart(fig_res, use_container_width=True)

    # ── Full Metrics Summary Table ────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    section_title("Comprehensive Model Comparison Matrix")
    matrix_df = mdf.copy()
    matrix_df["Model Rank"] = [4, 3, 2, 1] if best == "XGBoost" else [1, 2, 3, 4]
    matrix_df["Status"] = ["Baseline Model", "Non-linear Tree", "Bagging Ensemble", "★ Selected Best Model"]
    st.dataframe(matrix_df, use_container_width=True, hide_index=True)


def render() -> None:
    demo_banner("⚠️ Academic Demonstration: Evaluation metrics represent benchmark validation splits on Indian agricultural data. Full hyperparameter tuning will execute in Phase 2.")

    # ── Metric Glossary Expander ──────────────────────────────────
    with st.expander("📘 Academic Guide: Machine Learning Regression Evaluation Metrics", expanded=False):
        m1, m2, m3 = st.columns(3)
        with m1:
            st.markdown(
                """<div class="fs-card" style="height:100%;">
                <div style="font-family:'Plus Jakarta Sans',sans-serif;font-weight:700;color:#14532D;font-size:1.05rem;">MAE</div>
                <div style="font-size:0.8rem;color:#64748B;font-weight:600;margin-bottom:0.4rem;">Mean Absolute Error</div>
                <div style="font-size:0.84rem;color:#172B22;line-height:1.5;">
                  Measures the average magnitude of prediction errors without considering their direction.
                  <br><b>Formula:</b> <code>(1/n) * Σ |y - ŷ|</code>
                  <br><b>Lower is better.</b> Expressed directly in target units.
                </div>
                </div>""",
                unsafe_allow_html=True,
            )
        with m2:
            st.markdown(
                """<div class="fs-card" style="height:100%;">
                <div style="font-family:'Plus Jakarta Sans',sans-serif;font-weight:700;color:#14532D;font-size:1.05rem;">RMSE</div>
                <div style="font-size:0.8rem;color:#64748B;font-weight:600;margin-bottom:0.4rem;">Root Mean Squared Error</div>
                <div style="font-size:0.84rem;color:#172B22;line-height:1.5;">
                  Square root of the average of squared errors. Penalizes severe outlier errors much more heavily than MAE.
                  <br><b>Formula:</b> <code>sqrt((1/n) * Σ (y - ŷ)²)</code>
                  <br><b>Lower is better.</b> Critical for crop yield risk control.
                </div>
                </div>""",
                unsafe_allow_html=True,
            )
        with m3:
            st.markdown(
                """<div class="fs-card" style="height:100%;">
                <div style="font-family:'Plus Jakarta Sans',sans-serif;font-weight:700;color:#14532D;font-size:1.05rem;">R² Score</div>
                <div style="font-size:0.8rem;color:#64748B;font-weight:600;margin-bottom:0.4rem;">Coefficient of Determination</div>
                <div style="font-size:0.84rem;color:#172B22;line-height:1.5;">
                  Proportion of total variance in the dependent variable explained by the input features.
                  <br><b>Scale:</b> 0.0 to 1.0 (1.0 = perfect explanation).
                  <br><b>Higher is better.</b> Note: R² is not an accuracy percentage.
                </div>
                </div>""",
                unsafe_allow_html=True,
            )

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Tabs: Crop Yield Models & Crop Price Models ───────────────
    tab_yield_models, tab_price_models = st.tabs([
        "🌾 Crop Yield Predictive Models",
        "💰 Crop Market Price Predictive Models",
    ])

    with tab_yield_models:
        st.markdown(
            """<div style="background:#F0FDF4;border:1px solid #BBF7D0;border-radius:8px;padding:0.75rem 1rem;margin-bottom:1rem;color:#166534;font-size:0.88rem;">
            <b>Yield Regression Task:</b> Predicting continuous yield output in tonnes/hectare based on climate, soil texture, rainfall and farming inputs.
            </div>""",
            unsafe_allow_html=True,
        )
        _render_model_section(YIELD_MODEL_METRICS, BEST_YIELD, task="yield", seed=42)

    with tab_price_models:
        st.markdown(
            """<div style="background:#F0FDF4;border:1px solid #BBF7D0;border-radius:8px;padding:0.75rem 1rem;margin-bottom:1rem;color:#166534;font-size:0.88rem;">
            <b>Price Regression Task:</b> Predicting wholesale mandi modal trading rate in ₹/quintal incorporating seasonal time-lags and supply volumes.
            </div>""",
            unsafe_allow_html=True,
        )
        _render_model_section(PRICE_MODEL_METRICS, BEST_PRICE, task="price", seed=99)
