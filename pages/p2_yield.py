"""
FarmSathi Pro – Page 2: Crop Yield Prediction
Estimate agricultural productivity using the trained XGBoost regression model
"""
from __future__ import annotations

import html
import datetime
import streamlit as st
import plotly.graph_objects as go

from components.cards import result_card
from utils.helpers import section_title, info_panel, get_test_path_override, log_ui_error, sanitize_error_text
from services.prediction_engine import (
    get_yield_ui_metadata,
    predict_crop_yield,
    MAX_TEXT_FIELD_LEN,
)
from services.history_service import insert_prediction
from services.dashboard_service import invalidate_dashboard_cache

CUSTOM_OPTION = "Other (Custom Input)"

SOIL_TYPES = [
    "Alluvial",
    "Black (Regur)",
    "Red Loamy",
    "Laterite",
    "Sandy Loam",
    "Clay Loam",
    "Loamy",
]

IRRIGATION_TYPES = [
    "Canal Irrigation",
    "Tube Well / Borewell",
    "Drip Irrigation",
    "Sprinkler Irrigation",
    "Rainfed (Monsoon Dependent)",
    "Tank / Pond",
]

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


def _init_yield_state(meta: dict) -> None:
    """Initialize session state keys for the Crop Yield form safely."""
    crops = meta["crops"]
    states = meta["states"]
    seasons = meta["seasons"]

    if "yield_crop" not in st.session_state:
        st.session_state["yield_crop"] = "Rice" if "Rice" in crops else crops[0]
    if "yield_state" not in st.session_state:
        st.session_state["yield_state"] = "Telangana" if "Telangana" in states else states[0]
    if "yield_season" not in st.session_state:
        st.session_state["yield_season"] = "Kharif" if "Kharif" in seasons else seasons[0]
    if "yield_area" not in st.session_state:
        st.session_state["yield_area"] = 2.5
    if "yield_soil" not in st.session_state:
        st.session_state["yield_soil"] = SOIL_TYPES[0]
    if "yield_irrigation" not in st.session_state:
        st.session_state["yield_irrigation"] = IRRIGATION_TYPES[0]
    if "yield_fertilizer" not in st.session_state:
        st.session_state["yield_fertilizer"] = 90.0
    if "yield_rainfall" not in st.session_state:
        st.session_state["yield_rainfall"] = 750.0
    if "yield_temperature" not in st.session_state:
        st.session_state["yield_temperature"] = 26.0


def render() -> None:
    st.info(
        "🤖 **Live ML Inference Active (XGBoost Regressor):** Regional crop productivity is "
        "predicted from trained historical Ministry of Agriculture data across 9 approved staple crops. "
        "District-level historical acreage is resolved separately from your personal farm size."
    )

    try:
        meta = get_yield_ui_metadata()
    except Exception as exc:
        st.error(log_ui_error(
            "Yield metadata load",
            exc,
            "⚠️ Unable to load trained crop yield metadata artifacts. Verify deployment artifacts and logs.",
        ))
        return

    _init_yield_state(meta)

    crops_options = meta["crops"] + [CUSTOM_OPTION]
    states_options = meta["states"] + [CUSTOM_OPTION]
    seasons_options = meta["seasons"]

    # ── Top Action Buttons ────────────────────────────────────────
    btn_col1, btn_col2, btn_spacer = st.columns([1.2, 1.2, 2.5])
    with btn_col1:
        predict_btn = st.button("🌾 Predict Crop Yield", key="yield_predict_btn", type="primary", width="stretch")
    with btn_col2:
        load_example_btn = st.button("📋 Load Example Data", key="yield_example_btn", width="stretch")

    if load_example_btn:
        st.session_state["yield_crop"] = EXAMPLE_INPUTS["crop"]
        st.session_state["yield_state"] = EXAMPLE_INPUTS["state"]
        st.session_state["yield_district"] = EXAMPLE_INPUTS["district"]
        st.session_state["yield_season"] = EXAMPLE_INPUTS["season"]
        st.session_state["yield_area"] = float(EXAMPLE_INPUTS["area"])
        st.session_state["yield_soil"] = EXAMPLE_INPUTS["soil"]
        st.session_state["yield_irrigation"] = EXAMPLE_INPUTS["irrigation"]
        st.session_state["yield_fertilizer"] = float(EXAMPLE_INPUTS["fertilizer"])
        st.session_state["yield_rainfall"] = float(EXAMPLE_INPUTS["rainfall"])
        st.session_state["yield_temperature"] = float(EXAMPLE_INPUTS["temperature"])
        st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Group 1: Crop & Location Information ──────────────────────
    st.markdown('<div class="fs-form-group-title">🌱 Section 1: Crop & Location Information</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        crop_choice = st.selectbox(
            "Select Crop *",
            crops_options,
            key="yield_crop",
            help="Trained on 9 approved crops (Rice, Wheat, Maize, Cotton(lint), Soyabean, Arhar/Tur, Potato, Onion, Tomato).",
        )
        if crop_choice == CUSTOM_OPTION:
            crop = st.text_input("Enter Custom Crop Name *", placeholder="e.g. Rice", max_chars=MAX_TEXT_FIELD_LEN, key="yield_custom_crop")
        else:
            crop = crop_choice

    with c2:
        state_choice = st.selectbox(
            "Select State *",
            states_options,
            key="yield_state",
            help="Primary state where the farm is located.",
        )
        if state_choice == CUSTOM_OPTION:
            state = st.text_input("Enter Custom State Name *", placeholder="e.g. Telangana", max_chars=MAX_TEXT_FIELD_LEN, key="yield_custom_state")
        else:
            state = state_choice

    with c3:
        state_districts = meta["state_to_districts"].get(state, [])
        district_options = (state_districts + [CUSTOM_OPTION]) if state_districts else [CUSTOM_OPTION]
        # Ensure current session district stays valid on state switch
        curr_dist = st.session_state.get("yield_district", "")
        if curr_dist not in district_options:
            st.session_state["yield_district"] = district_options[0]

        dist_choice = st.selectbox("Select District *", district_options, key="yield_district")
        if dist_choice == CUSTOM_OPTION:
            district = st.text_input("Enter Custom District Name *", placeholder="e.g. Warangal", max_chars=MAX_TEXT_FIELD_LEN, key="yield_custom_district")
        else:
            district = dist_choice

    c4, c5 = st.columns(2)
    with c4:
        season = st.selectbox(
            "Select Season *",
            seasons_options,
            key="yield_season",
            help="Cropping season used by historical agricultural statistics.",
        )
    with c5:
        area = st.number_input(
            "Cultivated Land Area (in Hectares) *",
            min_value=0.0,
            max_value=10000.0,
            step=0.5,
            key="yield_area",
            help="Your personal cultivated land area (used exclusively to calculate estimated gross production = Yield × Area).",
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Group 2: Agricultural & Soil Information (Advisory Context) ─
    st.markdown('<div class="fs-form-group-title">🧪 Section 2: Soil, Water & Environmental Parameters (Farm Advisory Context)</div>', unsafe_allow_html=True)
    d1, d2, d3 = st.columns(3)
    with d1:
        soil = st.selectbox("Soil Classification", SOIL_TYPES, key="yield_soil")
    with d2:
        irrigation = st.selectbox("Primary Irrigation Source", IRRIGATION_TYPES, key="yield_irrigation")
    with d3:
        fertilizer = st.number_input("NPK Fertilizer Application (kg/ha)", min_value=0.0, max_value=600.0, step=10.0, key="yield_fertilizer")

    e1, e2 = st.columns(2)
    with e1:
        rainfall = st.number_input("Annual Expected Rainfall (mm)", min_value=50.0, max_value=4000.0, step=25.0, key="yield_rainfall")
    with e2:
        temperature = st.number_input("Mean Seasonal Temperature (°C)", min_value=5.0, max_value=50.0, step=0.5, key="yield_temperature")

    st.caption(
        "ℹ️ Note: Section 2 soil and weather inputs are recorded for farm advisory context. "
        "The trained XGBoost model uses regional crop, state, district, season, and historical district cultivation scale."
    )

    # ── Reset Form Action ─────────────────────────────────────────
    if st.button("🔄 Reset Form Fields", key="yield_reset"):
        for k in list(st.session_state.keys()):
            if k.startswith("yield_") or k == "_yield_last_saved_payload":
                del st.session_state[k]
        st.rerun()

    # ── Output Results Display ────────────────────────────────────
    if predict_btn:
        if area <= 0:
            st.error("⚠️ Validation Error: Cultivated land area must be greater than zero hectares to estimate farm production.")
            return
        if not str(crop).strip() or not str(state).strip() or not str(district).strip():
            st.error("⚠️ Validation Error: Please provide non-empty Crop, State, and District values.")
            return

        try:
            res = predict_crop_yield(
                crop=crop,
                state=state,
                district=district,
                season=season,
                user_farm_area_ha=float(area),
            )
        except ValueError as ve:
            st.error(f"⚠️ Input Validation Error: {sanitize_error_text(ve)}")
            return
        except FileNotFoundError as fe:
            st.error(log_ui_error(
                "Yield model artifact missing",
                fe,
                "⚠️ Model Artifact Error: Required crop yield model artifacts are missing. Please check application logs.",
            ))
            return
        except Exception as exc:
            st.error(log_ui_error(
                "Yield inference failure",
                exc,
                "⚠️ Inference Error: Unable to generate crop yield prediction. Please verify inputs or check logs.",
            ))
            return

        predicted_yield = res["predicted_yield_mt_ha"]
        total_production = res["total_farm_production_mt"]
        conf = res["confidence_band"]
        area_info = res["area_mapping"]
        enc_audit = res["encoding_audit"]
        today_iso = datetime.date.today().isoformat()
        today_date = datetime.date.today().strftime("%d %b %Y")

        # Persist successful yield prediction (guarded against duplicate rerun saves)
        yield_payload_sig = (
            res["target_crop"],
            state.strip(),
            district.strip(),
            res["season"],
            round(float(area), 4),
            round(float(predicted_yield), 4),
            today_iso,
        )
        if st.session_state.get("_yield_last_saved_payload") != yield_payload_sig:
            try:
                insert_prediction(
                    prediction_type="Yield",
                    crop=res["target_crop"],
                    state=state.strip(),
                    district=district.strip(),
                    market=None,
                    prediction_date=today_iso,
                    predicted_value=float(predicted_yield),
                    unit="MT/ha",
                    model_name=res["model_used"],
                    db_path=get_test_path_override("_history_db_path"),
                )
                st.session_state["_yield_last_saved_payload"] = yield_payload_sig
                invalidate_dashboard_cache()
            except Exception as hist_exc:
                st.warning(log_ui_error(
                    "Yield history DB save",
                    hist_exc,
                    "ℹ️ Prediction generated, but could not be saved to history storage.",
                ))

        st.markdown("<br>", unsafe_allow_html=True)
        st.success("✅ Crop Yield Estimation Generated by Trained XGBoost Model")

        # Surface any fallback or unknown encoding notices transparently
        unknown_fields = []
        if not enc_audit["is_known_state"]:
            unknown_fields.append("State")
        if not enc_audit["is_known_district"]:
            unknown_fields.append("District")
        if not enc_audit["is_known_season"]:
            unknown_fields.append("Season")

        if unknown_fields or area_info["mapping_source"] != "DISTRICT_HISTORICAL_TRAINING_MEDIAN":
            st.warning(
                f"ℹ️ **Fallback / Generalization Notice:** "
                f"{'Unseen category encoding (-1) applied for: ' + ', '.join(unknown_fields) + '. ' if unknown_fields else ''}"
                f"District acreage baseline resolved via `{area_info['mapping_source']}` "
                f"({area_info['district_acreage_used_ha']:,.1f} ha)."
            )

        section_title("Yield Prediction Results")
        res_col1, res_col2 = st.columns([1.1, 1], gap="medium")

        with res_col1:
            result_card(
                title="Predicted Agricultural Yield",
                value=f"{predicted_yield:.2f}",
                unit="MT / hectare",
                details={
                    "Target Crop":                 res["target_crop"],
                    "Geographic Location":         res["location"],
                    "Cropping Season":             res["season"],
                    "Farmer Cultivated Area":      f"{area:.2f} Hectares ({area * 2.471:.2f} Acres)",
                    "Estimated Total Production":  f"{total_production:,.2f} MT",
                    "Test RMSE Confidence Range":  f"{conf['lower_yield_mt_ha']:.2f} – {conf['upper_yield_mt_ha']:.2f} MT/ha",
                    "District Baseline Acreage":   f"{area_info['district_acreage_used_ha']:,.1f} ha ({area_info['mapping_source']})",
                    "Predictive Algorithm":        res["model_used"],
                    "Prediction Date":             today_date,
                },
            )

        with res_col2:
            section_title("ML Yield Benchmark across Approved Crops (MT/ha)")
            bench_rows = []
            for c_name in meta["crops"]:
                try:
                    c_res = predict_crop_yield(
                        crop=c_name,
                        state=state,
                        district=district,
                        season=season,
                        user_farm_area_ha=float(area),
                    )
                    bench_rows.append({
                        "Crop": c_res["target_crop"],
                        "Predicted_Yield_MT_Ha": round(c_res["predicted_yield_mt_ha"], 2),
                    })
                except Exception:
                    continue

            if bench_rows:
                import pandas as pd
                ydf = pd.DataFrame(bench_rows)
                colours = ["#14532D" if c == res["target_crop"] else "#94A3B8" for c in ydf["Crop"]]
                fig = go.Figure(go.Bar(
                    x=ydf["Crop"],
                    y=ydf["Predicted_Yield_MT_Ha"],
                    marker_color=colours,
                    text=ydf["Predicted_Yield_MT_Ha"],
                    textposition="auto",
                    textfont=dict(family="'Plus Jakarta Sans', sans-serif", weight="bold"),
                ))
                fig.update_layout(
                    title=f"XGBoost Predicted Yield in {district}, {state} ({season})",
                    height=360,
                    font_family="'Plus Jakarta Sans', sans-serif",
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)",
                    margin=dict(l=10, r=10, t=40, b=10),
                    xaxis=dict(gridcolor="#F1F5F9"),
                    yaxis=dict(gridcolor="#F1F5F9", title="Yield (MT/ha)"),
                )
                st.plotly_chart(fig, width="stretch")

        # Formula & Methodology Explanation Panel
        info_panel(
            "📐 Production Calculation & Acreage Separation",
            f"""
            <div style="font-size:0.9rem;line-height:1.6;">
              The estimated gross farm production is computed strictly by multiplying the model's regional yield forecast by your cultivated area:
              <br>
              <div style="background:#FFFFFF;border:1px solid #86EFAC;border-radius:8px;padding:0.6rem 1rem;margin:0.5rem 0;display:inline-block;font-family:monospace;font-size:1rem;color:#14532D;font-weight:700;">
                Estimated Production = {predicted_yield:.2f} MT/ha × {area:.2f} ha = {total_production:,.2f} MT
              </div>
              <ul style="margin:0.4rem 0 0 1.2rem;color:#172B22;">
                <li><b>District Macro-Acreage Separation:</b> The trained model expects historical district-level cultivation area (used: <b>{area_info['district_acreage_used_ha']:,.1f} ha</b>), not individual farm size.</li>
                <li><b>Advisory Farm Context:</b> Recorded profile — Soil: {html.escape(str(soil), quote=True)}, Irrigation: {html.escape(str(irrigation), quote=True)}, NPK: {fertilizer:.0f} kg/ha, Rainfall: {rainfall:.0f} mm, Temp: {temperature:.1f}°C.</li>
              </ul>
            </div>
            """,
        )
