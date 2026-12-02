"""
FarmSathi Pro – Page 3: Crop Price Prediction
Forecast single-date wholesale mandi modal prices using the trained LightGBM model
"""
from __future__ import annotations

import html
import datetime
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from components.cards import result_card
from utils.helpers import section_title, info_panel, get_test_path_override, log_ui_error, sanitize_error_text
from services.prediction_engine import (
    COMMODITY_NAME_MAPPING,
    get_price_ui_metadata,
    predict_crop_price,
    MAX_TEXT_FIELD_LEN,
)
from services.history_service import insert_prediction
from services.dashboard_service import invalidate_dashboard_cache

CUSTOM_OPTION = "Other (Custom Input)"

EXAMPLE_INPUTS = {
    "crop":        "Onion",
    "variety":     "Nasik",
    "grade":       "FAQ",
    "state":       "Maharashtra",
    "district":    "Nashik",
    "market":      "Lasalgaon",
    "has_lag":     True,
    "modal_price": 1850,
    "days_since":  1,
}

MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def _init_price_state(meta: dict) -> None:
    """Initialize session state keys for the Crop Price form safely."""
    crops = meta["crops"]
    states = meta["states"]
    grades = meta["grades"]

    if "price_crop" not in st.session_state:
        st.session_state["price_crop"] = "Onion" if "Onion" in crops else crops[0]
    if "price_grade" not in st.session_state:
        st.session_state["price_grade"] = "FAQ" if "FAQ" in grades else grades[0]
    if "price_state" not in st.session_state:
        st.session_state["price_state"] = "Maharashtra" if "Maharashtra" in states else states[0]
    if "price_date" not in st.session_state:
        st.session_state["price_date"] = datetime.date.today()
    if "price_has_lag" not in st.session_state:
        st.session_state["price_has_lag"] = True
    if "price_modal_rate" not in st.session_state:
        st.session_state["price_modal_rate"] = 1850
    if "price_days_since" not in st.session_state:
        st.session_state["price_days_since"] = 1


def render() -> None:
    st.info(
        "🤖 **Live ML Inference Active (LightGBM Regressor):** Predicts single-date wholesale mandi "
        "modal price (`₹/quintal`) across 9 approved commodities with APMC market normalization and "
        "training-derived fallback support. Multi-day (7/14/30-day) trajectories are not extrapolated."
    )

    try:
        meta = get_price_ui_metadata()
    except Exception as exc:
        st.error(log_ui_error(
            "Price metadata load",
            exc,
            "⚠️ Unable to load trained crop price metadata artifacts. Verify deployment artifacts and logs.",
        ))
        return

    _init_price_state(meta)

    crops_options = meta["crops"] + [CUSTOM_OPTION]
    states_options = meta["states"] + [CUSTOM_OPTION]
    grades_options = meta["grades"]

    # ── Top Action Buttons ────────────────────────────────────────
    btn_col1, btn_col2, btn_spacer = st.columns([1.2, 1.2, 2.5])
    with btn_col1:
        predict_btn = st.button("💰 Predict Market Price", key="price_predict_btn", type="primary", width="stretch")
    with btn_col2:
        load_example_btn = st.button("📋 Load Example Data", key="price_example_btn", width="stretch")

    if load_example_btn:
        st.session_state["price_crop"] = EXAMPLE_INPUTS["crop"]
        st.session_state["price_variety"] = EXAMPLE_INPUTS["variety"]
        st.session_state["price_grade"] = EXAMPLE_INPUTS["grade"]
        st.session_state["price_state"] = EXAMPLE_INPUTS["state"]
        st.session_state["price_district"] = EXAMPLE_INPUTS["district"]
        st.session_state["price_market"] = EXAMPLE_INPUTS["market"]
        st.session_state["price_has_lag"] = EXAMPLE_INPUTS["has_lag"]
        st.session_state["price_modal_rate"] = EXAMPLE_INPUTS["modal_price"]
        st.session_state["price_days_since"] = EXAMPLE_INPUTS["days_since"]
        st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Group 1: Crop & Mandi Information ─────────────────────────
    st.markdown('<div class="fs-form-group-title">🏷️ Section 1: Crop Variety & Mandi Location</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        crop_choice = st.selectbox(
            "Select Crop *",
            crops_options,
            key="price_crop",
            help="Select one of the 9 approved commodities.",
        )
        if crop_choice == CUSTOM_OPTION:
            crop = st.text_input("Enter Custom Crop *", placeholder="e.g. Onion", max_chars=MAX_TEXT_FIELD_LEN, key="price_custom_crop")
        else:
            crop = crop_choice

    with c2:
        mapped_comm = COMMODITY_NAME_MAPPING.get(crop.strip(), "") if isinstance(crop, str) else ""
        varieties = meta["commodity_to_varieties"].get(mapped_comm, ["Other"])
        variety_options = (varieties + [CUSTOM_OPTION]) if CUSTOM_OPTION not in varieties else varieties
        curr_var = st.session_state.get("price_variety", "")
        if curr_var not in variety_options:
            st.session_state["price_variety"] = "Other" if "Other" in variety_options else variety_options[0]

        var_choice = st.selectbox("Crop Variety", variety_options, key="price_variety")
        if var_choice == CUSTOM_OPTION:
            variety = st.text_input("Enter Custom Variety", value="Other", max_chars=MAX_TEXT_FIELD_LEN, key="price_custom_variety")
        else:
            variety = var_choice

    with c3:
        grade = st.selectbox("Produce Grade", grades_options, key="price_grade")

    d1, d2, d3 = st.columns(3)
    with d1:
        state_choice = st.selectbox("State *", states_options, key="price_state")
        if state_choice == CUSTOM_OPTION:
            state = st.text_input("Enter Custom State *", placeholder="e.g. Maharashtra", max_chars=MAX_TEXT_FIELD_LEN, key="price_custom_state")
        else:
            state = state_choice

    with d2:
        state_districts = meta["state_to_districts"].get(state, [])
        district_options = (state_districts + [CUSTOM_OPTION]) if state_districts else [CUSTOM_OPTION]
        curr_dist = st.session_state.get("price_district", "")
        if curr_dist not in district_options:
            st.session_state["price_district"] = district_options[0]

        dist_choice = st.selectbox("District *", district_options, key="price_district")
        if dist_choice == CUSTOM_OPTION:
            district = st.text_input("Enter Custom District *", placeholder="e.g. Nashik", max_chars=MAX_TEXT_FIELD_LEN, key="price_custom_district")
        else:
            district = dist_choice

    with d3:
        dist_markets = meta["district_to_markets"].get((state, district), [])
        market_options = (dist_markets + [CUSTOM_OPTION]) if dist_markets else [CUSTOM_OPTION]
        curr_mkt = st.session_state.get("price_market", "")
        if curr_mkt not in market_options:
            st.session_state["price_market"] = market_options[0]

        mkt_choice = st.selectbox("Regulated Mandi (APMC) *", market_options, key="price_market")
        if mkt_choice == CUSTOM_OPTION:
            market = st.text_input(
                "Enter Custom Mandi / APMC *",
                placeholder="e.g. Lasalgaon APMC",
                max_chars=MAX_TEXT_FIELD_LEN,
                key="price_custom_market",
                help="Trailing 'APMC' suffixes are automatically normalized.",
            )
        else:
            market = mkt_choice

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Group 2: Prediction Date & Historical Lag Input ───────────
    st.markdown('<div class="fs-form-group-title">📅 Section 2: Prediction Date & Historical Trading Rate</div>', unsafe_allow_html=True)
    e1, e2 = st.columns([1, 2])
    with e1:
        prediction_date = st.date_input(
            "Target Arrival / Prediction Date *",
            key="price_date",
            help="Single calendar date for which the modal mandi price is estimated.",
        )
    with e2:
        has_lag = st.checkbox(
            "Recent observed mandi modal price is available (Lag-1 quote)",
            key="price_has_lag",
            help="Uncheck if no recent market quote is available. Unchecked predictions use LightGBM native missing handling and historical District-Season-Commodity fallback.",
        )
        if has_lag:
            l1, l2 = st.columns(2)
            with l1:
                current_modal = st.number_input(
                    "Recent Observed Modal Rate (₹/quintal)",
                    min_value=0,
                    max_value=80000,
                    step=50,
                    key="price_modal_rate",
                    help="Actual observed modal price from the most recent prior trading session (passed strictly as Lag-1).",
                )
            with l2:
                days_since = st.number_input(
                    "Days Since Prior Quote",
                    min_value=1,
                    max_value=60,
                    step=1,
                    key="price_days_since",
                    help="Calendar gap since the recent observed quote.",
                )
        else:
            current_modal = None
            days_since = None
            st.caption(
                "ℹ️ Historical price lag unavailable — prediction will run in cold-start mode "
                "(native missing handling) alongside the District–Season–Commodity training fallback."
            )

    # ── Reset Form ────────────────────────────────────────────────
    if st.button("🔄 Reset Price Form", key="price_reset"):
        for k in list(st.session_state.keys()):
            if k.startswith("price_") or k == "_price_last_saved_payload":
                del st.session_state[k]
        st.rerun()

    # ── Output Display ────────────────────────────────────────────
    if predict_btn:
        if not str(crop).strip() or not str(state).strip() or not str(district).strip() or not str(market).strip():
            st.error("⚠️ Validation Error: Crop, State, District, and Regulated Mandi (APMC) are required.")
            return
        if has_lag and (current_modal is None or current_modal <= 0):
            st.error("⚠️ Validation Error: Recent observed modal price must be greater than ₹0/quintal when Lag-1 is enabled, or uncheck the box if unavailable.")
            return

        try:
            res = predict_crop_price(
                commodity=crop,
                state=state,
                district=district,
                market=market,
                variety=variety,
                grade=grade,
                arrival_date=prediction_date,
                recent_modal_price=float(current_modal) if (has_lag and current_modal) else None,
                days_since_last_arrival=float(days_since) if (has_lag and days_since) else None,
            )
        except ValueError as ve:
            st.error(f"⚠️ Input Validation Error: {sanitize_error_text(ve)}")
            return
        except FileNotFoundError as fe:
            st.error(log_ui_error(
                "Price model artifact missing",
                fe,
                "⚠️ Model Artifact Error: Required crop price model artifacts are missing. Please check application logs.",
            ))
            return
        except Exception as exc:
            st.error(log_ui_error(
                "Price inference failure",
                exc,
                "⚠️ Inference Error: Unable to generate crop price prediction. Please verify inputs or check logs.",
            ))
            return

        predicted_modal = res["predicted_modal_price_rs_qtl"]
        band = res["expected_price_band"]
        min_p = band["min_price_rs_qtl"]
        max_p = band["max_price_rs_qtl"]
        lag_info = res["lag_feature_handling"]
        enc_audit = res["encoding_audit"]

        # Persist successful price prediction (guarded against duplicate rerun saves)
        price_payload_sig = (
            res["commodity"],
            state.strip(),
            district.strip(),
            res["market"],
            variety.strip(),
            grade.strip(),
            res["arrival_date"],
            float(current_modal) if (has_lag and current_modal) else None,
            round(float(predicted_modal), 2),
        )
        if st.session_state.get("_price_last_saved_payload") != price_payload_sig:
            try:
                insert_prediction(
                    prediction_type="Price",
                    crop=res["commodity"],
                    state=state.strip(),
                    district=district.strip(),
                    market=res["market"],
                    prediction_date=res["arrival_date"],
                    predicted_value=float(predicted_modal),
                    unit="₹/quintal",
                    model_name=res["model_used"],
                    db_path=get_test_path_override("_history_db_path"),
                )
                st.session_state["_price_last_saved_payload"] = price_payload_sig
                invalidate_dashboard_cache()
            except Exception as hist_exc:
                st.warning(log_ui_error(
                    "Price history DB save",
                    hist_exc,
                    "ℹ️ Prediction generated, but could not be saved to history storage.",
                ))

        st.markdown("<br>", unsafe_allow_html=True)

        # Distinguish primary lag-conditioned inference vs cold-start / fallback transparently
        if lag_info["has_lag_1"]:
            st.success(f"✅ Single-Date Modal Price Predicted for {res['arrival_date']} (Primary LightGBM Model with User Lag-1)")
            mode_label = "Primary Model (LightGBM with Lag-1)"
        elif lag_info["fallback_available"]:
            fb_med = lag_info["fallback_median_price_rs_qtl"]
            fb_obs = lag_info["fallback_training_observations"]
            st.warning(
                f"ℹ️ **Cold-Start & Fallback Mode Active:** No recent lag quote was provided (`Has_Lag_1 = False`). "
                f"LightGBM predicted **₹{predicted_modal:,.2f}/quintal** using native missing-value routing, "
                f"alongside the training-only **District–Season–Commodity fallback median of ₹{fb_med:,.2f}/quintal** "
                f"(derived from {fb_obs:,} historical training records)."
            )
            mode_label = "Cold-Start LightGBM + District–Season–Commodity Fallback"
        else:
            st.warning(
                "⚠️ **Limited History & Fallback Unavailable:** Neither recent lag quotes nor a historical "
                "District–Season–Commodity fallback median exist for this combination. LightGBM prediction relies "
                "solely on Commodity and Seasonal calendar signals; uncertainty is higher."
            )
            mode_label = "Cold-Start LightGBM (No District–Season Fallback)"

        if not enc_audit["is_known_market"] or not enc_audit["is_known_district"] or not enc_audit["is_known_state"]:
            unseen_parts = [
                lbl for lbl, ok in [
                    ("State", enc_audit["is_known_state"]),
                    ("District", enc_audit["is_known_district"]),
                    ("Market", enc_audit["is_known_market"]),
                ] if not ok
            ]
            st.info(
                f"ℹ️ **Unseen Location Notice:** {', '.join(unseen_parts)} not found in training vocabulary "
                f"(normalized market: `{res['market_normalized']}`). Assigned unknown code `-1`; generalized via regional & commodity signals."
            )

        section_title("Single-Date Mandi Price Prediction Results")
        res_col1, res_col2 = st.columns([1.05, 1.35], gap="medium")

        with res_col1:
            lag_display = (
                f"₹{current_modal:,.0f}/quintal ({days_since}d prior)"
                if lag_info["has_lag_1"]
                else "Unavailable (Native NaN passed)"
            )
            fb_display = (
                f"₹{lag_info['fallback_median_price_rs_qtl']:,.2f}/quintal ({lag_info['fallback_training_observations']:,} train obs)"
                if lag_info["fallback_available"]
                else "Not available for this District/Season"
            )

            result_card(
                title="Predicted Modal Selling Price",
                value=f"₹{predicted_modal:,.2f}",
                unit="₹ / quintal",
                details={
                    "Prediction Date":          res["arrival_date"],
                    "Commodity & Variety":      f"{res['commodity']} ({variety}, {grade})",
                    "Regulated Mandi":          f"{res['market']} (Norm: {res['market_normalized']})",
                    "Location & Season":        f"{res['location']} ({res['season']})",
                    "Historical Lag Input":     lag_display,
                    "Training Fallback Median": fb_display,
                    "Inference Mode":           mode_label,
                    "Predictive Model":         res["model_used"],
                },
            )

            # Trading Band Summary
            third_col_title = "Fallback Median" if (not lag_info["has_lag_1"] and lag_info["fallback_available"]) else "Max Est. (+10%)"
            third_col_val = (
                f"₹{lag_info['fallback_median_price_rs_qtl']:,.0f}"
                if (not lag_info["has_lag_1"] and lag_info["fallback_available"])
                else f"₹{max_p:,.0f}"
            )
            st.markdown(
                f"""<div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:0.5rem;margin-top:0.75rem;">
                  <div style="background:#FFF1F2;border:1px solid #FECDD3;border-radius:8px;padding:0.75rem;text-align:center;">
                    <div style="font-size:0.7rem;font-weight:700;color:#9F1239;text-transform:uppercase;">Band Low (-10%)</div>
                    <div style="font-family:'Plus Jakarta Sans',sans-serif;font-size:1.1rem;font-weight:800;color:#E11D48;">₹{min_p:,.0f}</div>
                  </div>
                  <div style="background:#F0FDF4;border:2px solid #22C55E;border-radius:8px;padding:0.75rem;text-align:center;">
                    <div style="font-size:0.7rem;font-weight:700;color:#166534;text-transform:uppercase;">Predicted Modal</div>
                    <div style="font-family:'Plus Jakarta Sans',sans-serif;font-size:1.1rem;font-weight:800;color:#14532D;">₹{predicted_modal:,.0f}</div>
                  </div>
                  <div style="background:#FEF3C7;border:1px solid #FDE68A;border-radius:8px;padding:0.75rem;text-align:center;">
                    <div style="font-size:0.7rem;font-weight:700;color:#92400E;text-transform:uppercase;">{html.escape(str(third_col_title), quote=True)}</div>
                    <div style="font-family:'Plus Jakarta Sans',sans-serif;font-size:1.1rem;font-weight:800;color:#D97706;">{html.escape(str(third_col_val), quote=True)}</div>
                  </div>
                </div>""",
                unsafe_allow_html=True,
            )

        with res_col2:
            section_title("Historical Seasonal Price Baseline (₹/quintal)")
            mb = meta["monthly_baseline"]
            comm_hist = mb[mb["Commodity"] == res["commodity"]].sort_values("Month").copy()

            if not comm_hist.empty:
                comm_hist["Month_Label"] = comm_hist["Month"].apply(lambda m: MONTH_NAMES[int(m) - 1])
                fig_hist = go.Figure()
                fig_hist.add_trace(go.Scatter(
                    x=comm_hist["Month_Label"], y=comm_hist["Max_Price"],
                    mode="lines", name="75th Pct (Training)",
                    line=dict(color="#F59E0B", width=1.5, dash="dot"),
                ))
                fig_hist.add_trace(go.Scatter(
                    x=comm_hist["Month_Label"], y=comm_hist["Modal_Price"],
                    mode="lines+markers", name="Historical Median Modal",
                    line=dict(color="#166534", width=2.8),
                ))
                fig_hist.add_trace(go.Scatter(
                    x=comm_hist["Month_Label"], y=comm_hist["Min_Price"],
                    mode="lines", name="25th Pct (Training)",
                    line=dict(color="#94A3B8", width=1.5, dash="dot"),
                ))

                # Overlay the single-date prediction marker cleanly
                pred_month_label = MONTH_NAMES[prediction_date.month - 1]
                fig_hist.add_trace(go.Scatter(
                    x=[pred_month_label],
                    y=[predicted_modal],
                    mode="markers",
                    name=f"Predicted ({res['arrival_date']})",
                    marker=dict(color="#DC2626", size=14, symbol="star", line=dict(color="#FFFFFF", width=1.5)),
                ))

                fig_hist.update_layout(
                    title=f"Agmarknet Historical Monthly Spectrum for {res['commodity']} vs Predicted Modal Price",
                    height=380,
                    font_family="'Plus Jakarta Sans', sans-serif",
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)",
                    margin=dict(l=10, r=10, t=45, b=10),
                    xaxis=dict(gridcolor="#F1F5F9"),
                    yaxis=dict(gridcolor="#F1F5F9", title="Price (₹/quintal)"),
                    legend=dict(orientation="h", yanchor="bottom", y=-0.25, xanchor="center", x=0.5),
                )
                st.plotly_chart(fig_hist, width="stretch")
                st.caption(
                    f"ℹ️ Chart compares your single-date prediction for **{res['arrival_date']}** "
                    f"(red star) against real multi-year training distributions (`<= Aug 2025`). "
                    f"It does not project future multi-day price paths."
                )

        # Terminology & Scope Guide
        info_panel(
            "📘 APMC Mandi Terminology & Model Scope Guide",
            """
            <ul style="margin:0;padding-left:1.2rem;line-height:1.6;">
              <li><b>Modal Price (₹/quintal):</b> The rate at which the largest volume of produce is traded during a daily market session.</li>
              <li><b>Single-Date Prediction Scope:</b> The LightGBM model forecasts modal price for the specified arrival date only; multi-day horizons (7/14/30 days) are excluded to avoid unverified autoregressive drift.</li>
              <li><b>Cold-Start Fallback Logic:</b> When no prior trading quote is provided, missing lag features are kept as native missing values for LightGBM and paired with the training-only District–Season–Commodity historical median.</li>
              <li><b>APMC Normalization:</b> Trailing <code>APMC</code> suffixes are normalized automatically prior to market encoding.</li>
            </ul>
            """,
        )
