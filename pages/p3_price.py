"""
FarmSathi Pro – Page 3: Crop Price Prediction
Forecast wholesale mandi modal rates and 7-day price trajectories using ML models
"""
from __future__ import annotations
import datetime
import streamlit as st
from components.cards  import result_card
from components.charts import line_chart
from utils.helpers     import section_title, demo_banner, info_panel, get_districts_for_state, get_markets_for_state
from utils.sample_data import (
    CROPS, STATES, SAMPLE_PRICE_RESULTS, get_price_forecast, get_monthly_price_data,
)

EXAMPLE_INPUTS = {
    "crop":        "Onion",
    "variety":     "Nasik Red",
    "state":       "Maharashtra",
    "district":    "Nashik",
    "market":      "Lasalgaon Mandi",
    "modal_price": 1850,
}

CROP_VARIETIES: dict[str, list[str]] = {
    "Rice":      ["Basmati", "Sona Masuri", "IR-64", "Swarna", "Common"],
    "Wheat":     ["HD-2967", "PBW-343", "K-307", "Lok-1", "Sharbati"],
    "Cotton":    ["BT Cotton", "Desi Cotton", "American Long Staple"],
    "Maize":     ["Hybrid Yellow", "Composite", "Sweet Corn"],
    "Tomato":    ["Hybrid", "Desi Local", "Cherry Tomato"],
    "Onion":     ["Nasik Red", "White Onion", "Garlic Onion"],
    "Chilli":    ["Guntur Sannam", "Byadgi", "Teja", "Kashmiri"],
    "Groundnut": ["Bold", "Java", "TG-37A", "Runner"],
    "Soybean":   ["JS-335", "JS-9305", "Yellow Soybean"],
    "Mustard":   ["Pusa Bold", "Varuna", "Black Mustard"],
}


def render() -> None:
    demo_banner("⚠️ Demonstration Mode: Price forecasts are simulated using Agmarknet benchmark seasonal patterns. Real-time API integration will occur in Phase 2.")

    # ── Input Form ────────────────────────────────────────────────
    with st.form("price_forecast_form"):
        btn_col1, btn_col2, btn_spacer = st.columns([1.2, 1.2, 2.5])
        with btn_col1:
            predict_btn = st.form_submit_button("💰 Predict Market Price", type="primary", use_container_width=True)
        with btn_col2:
            load_example_btn = st.form_submit_button("📋 Load Example Data", use_container_width=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Group 1: Crop & Mandi Information ─────────────────────
        st.markdown('<div class="fs-form-group-title">🏷️ Section 1: Crop Variety & Mandi Location</div>', unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        with c1:
            def_crop = EXAMPLE_INPUTS["crop"] if load_example_btn else CROPS[0]
            crop = st.selectbox("Select Crop *", CROPS, index=CROPS.index(def_crop), help="Select the commodity to forecast.")
        with c2:
            varieties = CROP_VARIETIES.get(crop, ["General / Standard Grade"])
            def_variety = EXAMPLE_INPUTS["variety"] if load_example_btn and EXAMPLE_INPUTS["variety"] in varieties else varieties[0]
            variety = st.selectbox("Crop Variety / Grade", varieties, index=varieties.index(def_variety) if def_variety in varieties else 0)
        with c3:
            def_state = EXAMPLE_INPUTS["state"] if load_example_btn else STATES[0]
            state = st.selectbox("State *", STATES, index=STATES.index(def_state))

        d1, d2 = st.columns(2)
        with d1:
            districts = get_districts_for_state(state)
            def_dist = EXAMPLE_INPUTS["district"] if load_example_btn and EXAMPLE_INPUTS["district"] in districts else districts[0]
            district = st.selectbox("District *", districts, index=districts.index(def_dist) if def_dist in districts else 0)
        with d2:
            markets = get_markets_for_state(state)
            def_mkt = EXAMPLE_INPUTS["market"] if load_example_btn and EXAMPLE_INPUTS["market"] in markets else markets[0]
            market = st.selectbox("Regulated Mandi (APMC) *", markets, index=markets.index(def_mkt) if def_mkt in markets else 0)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Group 2: Forecast Horizon & Benchmark ─────────────────
        st.markdown('<div class="fs-form-group-title">📅 Section 2: Forecast Horizon & Recent Trading Rate</div>', unsafe_allow_html=True)
        e1, e2, e3 = st.columns(3)
        with e1:
            forecast_start = st.date_input("Forecast Start Date", value=datetime.date.today(), min_value=datetime.date.today())
        with e2:
            forecast_period = st.selectbox("Forecast Horizon", ["7 Days", "14 Days", "30 Days"])
        with e3:
            def_modal = EXAMPLE_INPUTS["modal_price"] if load_example_btn else 2100
            current_modal = st.number_input(
                "Recent Benchmark Modal Rate (₹/quintal)",
                min_value=200, max_value=80000,
                value=int(def_modal), step=50,
                help="Reference price from the most recent trading session.",
            )

    # ── Reset Form ────────────────────────────────────────────────
    if st.button("🔄 Reset Price Form", key="price_reset"):
        st.rerun()

    # ── Forecast Output Display ───────────────────────────────────
    if predict_btn:
        base_price = SAMPLE_PRICE_RESULTS.get(crop, current_modal)
        delta_pct = 4.8  # Demo percentage movement
        predicted_modal = int(base_price * (1 + delta_pct / 100))
        min_p = int(predicted_modal * 0.90)
        max_p = int(predicted_modal * 1.10)

        st.markdown("<br>", unsafe_allow_html=True)
        st.success("✅ Market Price Trajectory Generated (Demo Mode)")

        section_title("Mandi Price Forecast Results")
        res_col1, res_col2 = st.columns([1, 1.4], gap="medium")

        with res_col1:
            result_card(
                title="Predicted Modal Selling Price",
                value=f"₹{predicted_modal:,}",
                unit="per quintal",
                details={
                    "Commodity":           f"{crop} ({variety})",
                    "Regulated Mandi":     market,
                    "Location":            f"{district}, {state}",
                    "Recent Benchmark":    f"₹{current_modal:,}/qtl",
                    "Forecast Trend":      f"▲ +{delta_pct:.1f}% expected over next 7 days",
                    "Forecast Horizon":    forecast_period,
                    "Predictive Model":    "Random Forest Regressor (Time-lagged features)",
                },
            )

            # Price Band Summary
            st.markdown(
                f"""<div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:0.5rem;margin-top:0.75rem;">
                  <div style="background:#FFF1F2;border:1px solid #FECDD3;border-radius:8px;padding:0.75rem;text-align:center;">
                    <div style="font-size:0.7rem;font-weight:700;color:#9F1239;text-transform:uppercase;">Min Price</div>
                    <div style="font-family:'Plus Jakarta Sans',sans-serif;font-size:1.1rem;font-weight:800;color:#E11D48;">₹{min_p:,}</div>
                  </div>
                  <div style="background:#F0FDF4;border:2px solid #22C55E;border-radius:8px;padding:0.75rem;text-align:center;">
                    <div style="font-size:0.7rem;font-weight:700;color:#166534;text-transform:uppercase;">Modal Price</div>
                    <div style="font-family:'Plus Jakarta Sans',sans-serif;font-size:1.1rem;font-weight:800;color:#14532D;">₹{predicted_modal:,}</div>
                  </div>
                  <div style="background:#FEF3C7;border:1px solid #FDE68A;border-radius:8px;padding:0.75rem;text-align:center;">
                    <div style="font-size:0.7rem;font-weight:700;color:#92400E;text-transform:uppercase;">Max Price</div>
                    <div style="font-family:'Plus Jakarta Sans',sans-serif;font-size:1.1rem;font-weight:800;color:#D97706;">₹{max_p:,}</div>
                  </div>
                </div>""",
                unsafe_allow_html=True,
            )

        with res_col2:
            section_title("7-Day Mandi Price Trajectory (₹/quintal)")
            fc_df = get_price_forecast(base_price=predicted_modal)
            fig_fc = line_chart(
                fc_df, x="Date", y="Price",
                title=f"7-Day Expected Price Curve for {crop} at {market}",
                height=320,
            )
            st.plotly_chart(fig_fc, use_container_width=True)

        # Historical Trend Chart
        st.markdown("<br>", unsafe_allow_html=True)
        section_title("Historical Monthly Price Baseline")
        hist_df = get_monthly_price_data(crop)
        fig_hist = line_chart(
            hist_df, x="Month",
            y=["Min_Price", "Modal_Price", "Max_Price"],
            title=f"Annual Min, Modal & Max Price Spectrum for {crop} (₹/qtl)",
            height=290,
        )
        st.plotly_chart(fig_hist, use_container_width=True)

        # Terminology Card
        info_panel(
            "📘 APMC Mandi Terminology Guide",
            """
            <ul style="margin:0;padding-left:1.2rem;line-height:1.6;">
              <li><b>Modal Price (सर्वाधिक प्रचलित भाव)</b>: The transaction price at which the largest volume of agricultural produce was traded during the market session. It represents the truest market rate.</li>
              <li><b>Minimum Price</b>: The lower bound at which lower quality lots or distressed produce were settled.</li>
              <li><b>Maximum Price</b>: The peak rate paid for grade-A premium standard produce during peak buyer competition.</li>
              <li><b>APMC (Agricultural Produce Market Committee)</b>: Government-regulated wholesale yard where open bidding ensures fair transaction discovery.</li>
            </ul>
            """,
        )
