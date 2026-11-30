"""
FarmSathi Pro – Page 7: Reports & Downloads
Generate and export structured agricultural intelligence reports and CSV summaries
"""
from __future__ import annotations
import io
import csv
import datetime
import streamlit as st
import pandas as pd
from utils.helpers     import section_title, demo_banner, info_panel
from utils.sample_data import (
    CROPS, STATES,
    YIELD_MODEL_METRICS, PRICE_MODEL_METRICS,
    get_price_forecast, SAMPLE_YIELD_RESULTS, SAMPLE_PRICE_RESULTS,
)
from components.charts import line_chart, model_comparison_bar


def _generate_yield_csv(crop: str, state: str, district: str, area: float, season: str, yield_val: float) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerows([
        ["FARMSATHI PRO – CROP YIELD PREDICTION REPORT"],
        ["Generated Date", datetime.date.today().strftime("%d %B %Y")],
        ["Application Platform", "FarmSathi Pro (AI Agricultural Intelligence Platform)"],
        [],
        ["ATTRIBUTE", "VALUE"],
        ["Commodity", crop],
        ["State", state],
        ["District", district],
        ["Cropping Season", season],
        ["Cultivated Land (ha)", f"{area:.2f}"],
        ["Cultivated Land (acres)", f"{area * 2.471:.2f}"],
        ["Predicted Yield (tonnes/ha)", f"{yield_val:.2f}"],
        ["Gross Estimated Production (tonnes)", f"{yield_val * area:.2f}"],
        ["Algorithm Model", "XGBoost Regressor (Trained Ensemble)"],
        [],
        ["DISCLAIMER", "This report is generated for planning purposes based on benchmark model simulations."],
    ])
    return buf.getvalue()


def _generate_price_csv(crop: str, market: str, state: str, modal: int, min_p: int, max_p: int) -> str:
    fc_df = get_price_forecast(base_price=modal)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerows([
        ["FARMSATHI PRO – CROP PRICE FORECAST REPORT"],
        ["Generated Date", datetime.date.today().strftime("%d %B %Y")],
        ["Commodity", crop],
        ["Wholesale Mandi (APMC)", market],
        ["State", state],
        ["Baseline Modal Rate (₹/qtl)", modal],
        ["Expected Min Rate (₹/qtl)", min_p],
        ["Expected Max Rate (₹/qtl)", max_p],
        [],
        ["FORECAST DATE", "PREDICTED PRICE (₹/QUINTAL)"],
    ])
    for _, row in fc_df.iterrows():
        writer.writerow([row["Date"], row["Price"]])
    writer.writerows([
        [],
        ["DISCLAIMER", "Wholesale prices are subject to dynamic real-time market arrivals and quality grading."],
    ])
    return buf.getvalue()


def _generate_model_csv() -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerows([
        ["FARMSATHI PRO – MACHINE LEARNING MODEL PERFORMANCE BENCHMARK"],
        ["Generated Date", datetime.date.today().strftime("%d %B %Y")],
        [],
        ["1. CROP YIELD REGRESSION MODELS (Target: tonnes/ha)"],
        ["Algorithm", "MAE", "RMSE", "R² Score", "Selection Status"],
    ])
    for m, v in YIELD_MODEL_METRICS.items():
        writer.writerow([m, v["MAE"], v["RMSE"], v["R2"], "★ Best Model" if m == "XGBoost" else "Standard Model"])
    writer.writerows([
        [],
        ["2. CROP PRICE REGRESSION MODELS (Target: ₹/quintal)"],
        ["Algorithm", "MAE", "RMSE", "R² Score", "Selection Status"],
    ])
    for m, v in PRICE_MODEL_METRICS.items():
        writer.writerow([m, v["MAE"], v["RMSE"], v["R2"], "★ Best Model" if m == "XGBoost" else "Standard Model"])
    return buf.getvalue()


def render() -> None:
    demo_banner("⚠️ Demonstration Mode: Reports export structured CSV datasets matching benchmark data. Database archiving will connect in Phase 2.")

    tab_yield_rep, tab_price_rep, tab_model_rep = st.tabs([
        "🌾 Crop Yield Report",
        "💰 Crop Price Report",
        "🤖 Model Evaluation Report",
    ])

    # ── TAB 1: Yield Report ───────────────────────────────────────
    with tab_yield_rep:
        section_title("Configure & Generate Crop Yield Prediction Report")
        
        with st.form("form_rep_yield"):
            r1, r2 = st.columns(2)
            with r1:
                crop = st.selectbox("Crop Commodity", CROPS, key="rep_crop")
                state = st.selectbox("State", STATES, key="rep_state")
                season = st.selectbox("Season", ["Kharif", "Rabi", "Zaid", "Whole Year"], key="rep_season")
            with r2:
                district = st.text_input("District Name", value="Warangal", key="rep_dist")
                area = st.number_input("Cultivated Area (Hectares)", min_value=0.1, value=3.5, step=0.5, key="rep_area")
            
            generate_yield_btn = st.form_submit_button("📄 Generate Yield Summary", type="primary")

        if generate_yield_btn:
            yield_val = SAMPLE_YIELD_RESULTS.get(crop, 2.8)
            total_prod = yield_val * area

            st.markdown("<br>", unsafe_allow_html=True)
            st.success("✅ Yield Summary Report Generated Successfully")

            # Report Preview Card
            st.markdown(
                f"""<div style="background:#FFFFFF;border:1px solid #E5E7EB;border-radius:12px;padding:1.5rem;box-shadow:0 2px 6px rgba(0,0,0,0.05);margin-bottom:1rem;">
                  <div style="display:flex;justify-content:space-between;align-items:center;border-bottom:2px solid #DCFCE7;padding-bottom:0.75rem;margin-bottom:1rem;">
                    <div>
                      <div style="font-family:'Plus Jakarta Sans',sans-serif;font-size:1.15rem;font-weight:800;color:#14532D;">🌾 Crop Yield Prediction Assessment</div>
                      <div style="font-size:0.78rem;color:#64748B;">FarmSathi Pro Intelligence · Generated on {datetime.date.today().strftime('%d %B %Y')}</div>
                    </div>
                    <span class="fs-badge fs-badge-green">Validated Report</span>
                  </div>
                  <table style="width:100%;border-collapse:collapse;font-size:0.88rem;">
                    <tr><td style="padding:0.45rem 0.6rem;color:#64748B;width:200px;">Crop Commodity</td><td style="font-weight:700;color:#172B22;">{crop}</td></tr>
                    <tr style="background:#F8FAFC;"><td style="padding:0.45rem 0.6rem;color:#64748B;">Geographic Location</td><td style="font-weight:700;color:#172B22;">{district}, {state}</td></tr>
                    <tr><td style="padding:0.45rem 0.6rem;color:#64748B;">Cropping Season</td><td style="font-weight:600;">{season}</td></tr>
                    <tr style="background:#F8FAFC;"><td style="padding:0.45rem 0.6rem;color:#64748B;">Cultivated Area</td><td style="font-weight:700;">{area:.2f} ha ({area * 2.471:.2f} acres)</td></tr>
                    <tr><td style="padding:0.45rem 0.6rem;color:#64748B;">Estimated Productivity</td><td style="font-weight:800;color:#166534;font-size:1.1rem;">{yield_val:.2f} tonnes/ha</td></tr>
                    <tr style="background:#F8FAFC;"><td style="padding:0.45rem 0.6rem;color:#64748B;">Gross Production Estimate</td><td style="font-weight:800;color:#14532D;font-size:1.1rem;">{total_prod:.2f} tonnes</td></tr>
                  </table>
                </div>""",
                unsafe_allow_html=True,
            )

            csv_text = _generate_yield_csv(crop, state, district, area, season, yield_val)
            st.download_button(
                label="⬇️ Download Yield Assessment (CSV Format)",
                data=csv_text.encode("utf-8"),
                file_name=f"farmsathi_yield_report_{crop.lower()}_{datetime.date.today()}.csv",
                mime="text/csv",
            )

    # ── TAB 2: Price Report ───────────────────────────────────────
    with tab_price_rep:
        section_title("Configure & Generate Mandi Price Forecast Report")
        
        with st.form("form_rep_price"):
            p1, p2 = st.columns(2)
            with p1:
                p_crop = st.selectbox("Commodity", CROPS, key="rep_pcrop")
                p_state = st.selectbox("State", STATES, key="rep_pstate")
            with p2:
                p_market = st.text_input("Regulated Mandi (APMC)", value="Lasalgaon APMC", key="rep_pmarket")
                p_period = st.selectbox("Forecast Period", ["7 Days", "14 Days", "30 Days"], key="rep_pperiod")

            generate_price_btn = st.form_submit_button("📄 Generate Price Summary", type="primary")

        if generate_price_btn:
            modal_base = SAMPLE_PRICE_RESULTS.get(p_crop, 2200)
            min_base = int(modal_base * 0.90)
            max_base = int(modal_base * 1.10)
            fc_df = get_price_forecast(base_price=modal_base)

            st.markdown("<br>", unsafe_allow_html=True)
            st.success("✅ Market Price Trajectory Report Generated Successfully")

            pr1, pr2 = st.columns([1, 1.4], gap="medium")
            with pr1:
                st.markdown(
                    f"""<div style="background:#FFFFFF;border:1px solid #E5E7EB;border-radius:12px;padding:1.4rem;box-shadow:0 2px 6px rgba(0,0,0,0.05);">
                    <div style="font-family:'Plus Jakarta Sans',sans-serif;font-size:1.05rem;font-weight:700;color:#14532D;margin-bottom:0.75rem;">💰 Wholesale Mandi Price Summary</div>
                    <table style="width:100%;border-collapse:collapse;font-size:0.86rem;">
                      <tr><td style="padding:0.35rem 0;color:#64748B;">Commodity</td><td style="font-weight:700;">{p_crop}</td></tr>
                      <tr><td style="padding:0.35rem 0;color:#64748B;">Regulated Mandi</td><td style="font-weight:700;">{p_market}</td></tr>
                      <tr><td style="padding:0.35rem 0;color:#64748B;">State</td><td>{p_state}</td></tr>
                      <tr><td style="padding:0.35rem 0;color:#64748B;">Modal Price</td><td style="font-weight:800;color:#14532D;font-size:1.05rem;">₹{modal_base:,}/qtl</td></tr>
                      <tr><td style="padding:0.35rem 0;color:#64748B;">Minimum Rate</td><td style="color:#E11D48;font-weight:700;">₹{min_base:,}/qtl</td></tr>
                      <tr><td style="padding:0.35rem 0;color:#64748B;">Maximum Rate</td><td style="color:#D97706;font-weight:700;">₹{max_base:,}/qtl</td></tr>
                      <tr><td style="padding:0.35rem 0;color:#64748B;">Forecast Horizon</td><td>{p_period}</td></tr>
                    </table>
                    </div>""",
                    unsafe_allow_html=True,
                )

            with pr2:
                fig_rep_fc = line_chart(
                    fc_df, x="Date", y="Price",
                    title=f"7-Day Predicted Trajectory for {p_crop} (₹/qtl)",
                    height=280,
                )
                st.plotly_chart(fig_rep_fc, use_container_width=True)

            csv_price_text = _generate_price_csv(p_crop, p_market, p_state, modal_base, min_base, max_base)
            st.download_button(
                label="⬇️ Download Price Forecast Summary (CSV Format)",
                data=csv_price_text.encode("utf-8"),
                file_name=f"farmsathi_price_report_{p_crop.lower()}_{datetime.date.today()}.csv",
                mime="text/csv",
            )

    # ── TAB 3: Model Performance Report ───────────────────────────
    with tab_model_rep:
        section_title("Comprehensive Machine Learning Algorithm Evaluation Report")
        st.markdown(
            '<div class="fs-info-panel">This academic evaluation summarizes the performance matrix across Linear Regression, Decision Tree, Random Forest and XGBoost algorithms.</div>',
            unsafe_allow_html=True,
        )

        m_models = list(YIELD_MODEL_METRICS.keys())
        best_yield_model = "XGBoost"

        c1, c2, c3 = st.columns(3)
        with c1:
            fig1 = model_comparison_bar(m_models, [YIELD_MODEL_METRICS[m]["MAE"] for m in m_models], "Yield MAE (tonnes/ha)", height=260, best_idx=m_models.index(best_yield_model))
            st.plotly_chart(fig1, use_container_width=True)
        with c2:
            fig2 = model_comparison_bar(m_models, [YIELD_MODEL_METRICS[m]["RMSE"] for m in m_models], "Yield RMSE (tonnes/ha)", height=260, best_idx=m_models.index(best_yield_model))
            st.plotly_chart(fig2, use_container_width=True)
        with c3:
            fig3 = model_comparison_bar(m_models, [YIELD_MODEL_METRICS[m]["R2"] for m in m_models], "Yield R² Score [0–1]", height=260, best_idx=m_models.index(best_yield_model))
            st.plotly_chart(fig3, use_container_width=True)

        st.success(f"★ Champion Model Selected: **{best_yield_model} Regressor** (Lowest RMSE, Highest R² Score)")

        csv_model_text = _generate_model_csv()
        st.download_button(
            label="⬇️ Download Full Model Benchmark Evaluation (CSV Format)",
            data=csv_model_text.encode("utf-8"),
            file_name=f"farmsathi_model_evaluation_{datetime.date.today()}.csv",
            mime="text/csv",
        )
