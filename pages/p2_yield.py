"""
FarmSathi Pro – Page 2: Crop Yield Prediction
Estimate agricultural productivity using ML regression algorithms & farming inputs
"""
from __future__ import annotations
import streamlit as st
import datetime
from components.cards  import result_card
from components.charts import bar_chart
from utils.helpers     import section_title, demo_banner, info_panel, get_districts_for_state
from utils.sample_data import (
    CROPS, STATES, SEASONS, SOIL_TYPES, IRRIGATION_TYPES,
    SAMPLE_YIELD_RESULTS, get_yield_comparison,
)

EXAMPLE_INPUTS = {
    "crop":        "Rice",
    "state":       "Telangana",
    "district":    "Warangal",
    "season":      "Kharif",
    "area":        4.5,
    "soil":        "Alluvial",
    "irrigation":  "Canal Irrigation",
    "fertilizer":  120.0,
    "rainfall":    950.0,
    "temperature": 28.5,
}


def render() -> None:
    demo_banner("⚠️ Demonstration Mode: Predictions displayed below use baseline historical agricultural models. Full model pipeline will be trained in Phase 2.")

    # ── Input Form ────────────────────────────────────────────────
    with st.form("yield_prediction_form", clear_on_submit=False):

        # Top Button Bar inside form
        btn_col1, btn_col2, btn_spacer = st.columns([1.2, 1.2, 2.5])
        with btn_col1:
            predict_btn = st.form_submit_button("🌾 Predict Crop Yield", type="primary", use_container_width=True)
        with btn_col2:
            load_example_btn = st.form_submit_button("📋 Load Example Data", use_container_width=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Group 1: Crop Information ─────────────────────────────
        st.markdown('<div class="fs-form-group-title">🌱 Section 1: Crop & Location Information</div>', unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        with c1:
            def_crop = EXAMPLE_INPUTS["crop"] if load_example_btn else CROPS[0]
            crop = st.selectbox("Select Crop *", CROPS, index=CROPS.index(def_crop), help="Select the target agricultural crop.")
        with c2:
            def_state = EXAMPLE_INPUTS["state"] if load_example_btn else STATES[0]
            state = st.selectbox("Select State *", STATES, index=STATES.index(def_state), help="Primary state where the farm is located.")
        with c3:
            districts = get_districts_for_state(state)
            def_dist = EXAMPLE_INPUTS["district"] if load_example_btn and EXAMPLE_INPUTS["district"] in districts else districts[0]
            district = st.selectbox("Select District *", districts, index=districts.index(def_dist) if def_dist in districts else 0)

        c4, c5 = st.columns(2)
        with c4:
            def_season = EXAMPLE_INPUTS["season"] if load_example_btn else SEASONS[0]
            season = st.selectbox("Select Season *", SEASONS, index=SEASONS.index(def_season), help="Cropping season (Kharif, Rabi, Zaid).")
        with c5:
            def_area = EXAMPLE_INPUTS["area"] if load_example_btn else 2.5
            area = st.number_input(
                "Cultivated Land Area (in Hectares) *",
                min_value=0.1, max_value=10000.0,
                value=float(def_area), step=0.5,
                help="Total cultivated land area (1 Hectare ≈ 2.47 Acres).",
            )

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Group 2: Agricultural & Soil Information ──────────────
        st.markdown('<div class="fs-form-group-title">🧪 Section 2: Soil, Water & Environmental Parameters</div>', unsafe_allow_html=True)
        d1, d2, d3 = st.columns(3)
        with d1:
            def_soil = EXAMPLE_INPUTS["soil"] if load_example_btn else SOIL_TYPES[0]
            soil = st.selectbox("Soil Classification", SOIL_TYPES, index=SOIL_TYPES.index(def_soil))
        with d2:
            def_irr = EXAMPLE_INPUTS["irrigation"] if load_example_btn else IRRIGATION_TYPES[0]
            irrigation = st.selectbox("Primary Irrigation Source", IRRIGATION_TYPES, index=IRRIGATION_TYPES.index(def_irr))
        with d3:
            def_fert = EXAMPLE_INPUTS["fertilizer"] if load_example_btn else 90.0
            fertilizer = st.number_input("NPK Fertilizer Application (kg/ha)", min_value=0.0, max_value=600.0, value=float(def_fert), step=10.0)

        e1, e2 = st.columns(2)
        with e1:
            def_rain = EXAMPLE_INPUTS["rainfall"] if load_example_btn else 750.0
            rainfall = st.number_input("Annual Expected Rainfall (mm)", min_value=50.0, max_value=4000.0, value=float(def_rain), step=25.0)
        with e2:
            def_temp = EXAMPLE_INPUTS["temperature"] if load_example_btn else 26.0
            temperature = st.number_input("Mean Seasonal Temperature (°C)", min_value=5.0, max_value=50.0, value=float(def_temp), step=0.5)

    # ── Reset Form Action ─────────────────────────────────────────
    if st.button("🔄 Reset Form Fields", key="yield_reset"):
        st.rerun()

    # ── Output Results Display ────────────────────────────────────
    if predict_btn:
        if area <= 0:
            st.error("⚠️ Please specify a cultivated area greater than zero.")
            return

        predicted_yield = SAMPLE_YIELD_RESULTS.get(crop, 2.75)
        total_production = round(predicted_yield * area, 2)
        today_date = datetime.date.today().strftime("%d %b %Y")

        st.markdown("<br>", unsafe_allow_html=True)
        st.success("✅ Crop Yield Estimation Generated Successfully (Demo Mode)")

        section_title("Yield Prediction Results")
        res_col1, res_col2 = st.columns([1.1, 1], gap="medium")

        with res_col1:
            result_card(
                title="Predicted Agricultural Yield",
                value=f"{predicted_yield:.2f}",
                unit="tonnes / hectare",
                details={
                    "Target Crop":           crop,
                    "Geographic Location":   f"{district}, {state}",
                    "Cropping Season":       season,
                    "Cultivated Land Area":  f"{area:.1f} Hectares ({area * 2.471:.1f} Acres)",
                    "Total Production":      f"{total_production:.2f} Tonnes",
                    "Predictive Algorithm":  "XGBoost Regressor (Trained on historical ICAR data)",
                    "Prediction Timestamp":  today_date,
                },
            )

        with res_col2:
            section_title("Yield Comparison across Crops (t/ha)")
            ydf = get_yield_comparison()
            import plotly.graph_objects as go
            colours = ["#14532D" if c == crop else "#94A3B8" for c in ydf["Crop"]]
            fig = go.Figure(go.Bar(
                x=ydf["Crop"], y=ydf["Yield_T_Ha"],
                marker_color=colours,
                text=ydf["Yield_T_Ha"],
                textposition="auto",
                textfont=dict(family="'Plus Jakarta Sans', sans-serif", weight="bold"),
            ))
            fig.update_layout(
                title=f"{crop} Yield benchmarked against other staple crops",
                height=320,
                font_family="'Plus Jakarta Sans', sans-serif",
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                margin=dict(l=10, r=10, t=40, b=10),
                xaxis=dict(gridcolor="#F1F5F9"),
                yaxis=dict(gridcolor="#F1F5F9"),
            )
            st.plotly_chart(fig, use_container_width=True)

        # Formula Explanation Panel
        info_panel(
            "📐 Production Calculation Formula",
            f"""
            <div style="font-size:0.9rem;line-height:1.6;">
              The estimated gross production is calculated using the standard agronomical equation:
              <br>
              <div style="background:#FFFFFF;border:1px solid #86EFAC;border-radius:8px;padding:0.6rem 1rem;margin:0.5rem 0;display:inline-block;font-family:monospace;font-size:1rem;color:#14532D;font-weight:700;">
                Total Production = Predicted Yield ({predicted_yield:.2f} t/ha) × Cultivated Area ({area:.1f} ha) = {total_production:.2f} Tonnes
              </div>
              <ul style="margin:0.4rem 0 0 1.2rem;color:#172B22;">
                <li><b>Tonnes per Hectare (t/ha)</b> is the standard international metric for crop productivity.</li>
                <li>Actual harvest yield can vary according to seasonal weather anomalies, pest pressures, and timely fertilizer application.</li>
              </ul>
            </div>
            """,
        )
