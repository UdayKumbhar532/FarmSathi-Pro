import os
import sys
import re
import pathlib
import datetime
import traceback
from unittest.mock import patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import joblib
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest
from services import prediction_engine as pe


def main():
    print("=" * 80)
    print("FARMSATHI PRO: FINAL VERIFICATION OF PHASE 4 STEP 3 (10 CRITERIA)")
    print("=" * 80)

    checks = []

    def record(cid, name, ok, detail):
        status = "PASS" if ok else "FAIL"
        checks.append((cid, name, status, detail))
        print(f"  [{status}] {cid}. {name}: {detail}")

    # ── CHECK 8 (Static Audit first): No mock/hardcoded/sine-wave code ──────
    try:
        y_src = pathlib.Path("pages/p2_yield.py").read_text(encoding="utf-8")
        p_src = pathlib.Path("pages/p3_price.py").read_text(encoding="utf-8")
        forbidden_tokens = [
            "SAMPLE_YIELD_RESULTS", "SAMPLE_PRICE_RESULTS",
            "get_yield_comparison", "get_price_forecast", "get_monthly_price_data",
            "delta_pct = 4.8", "demo_banner", "sin(", "7-Day Mandi Price Trajectory",
            "Forecast Horizon"
        ]
        found_y = [t for t in forbidden_tokens if t in y_src]
        found_p = [t for t in forbidden_tokens if t in p_src]
        ok8 = (len(found_y) == 0 and len(found_p) == 0)
        record(8, "No hardcoded 4.8%, sine-wave, or sample predictions remain", ok8,
               f"p2_yield forbidden={found_y}, p3_price forbidden={found_p}")
    except Exception:
        record(8, "Static mock audit", False, traceback.format_exc())

    # ── CHECKS 1, 2, 3, 4: Yield Page UI & Real XGBoost Parity ─────────────
    try:
        def run_yield():
            import pages.p2_yield as ypage
            ypage.render()

        at_y = AppTest.from_function(run_yield, default_timeout=30)
        at_y.run()
        at_y.button(key="yield_example_btn").click().run()
        at_y.button(key="yield_predict_btn").click().run()
        assert not at_y.exception, f"Yield UI error: {at_y.exception}"

        # Extract rendered HTML from markdown blocks (result_card uses st.markdown)
        html_y1 = "\n".join(m.value for m in at_y.markdown)
        val_match1 = re.search(r'class="fs-result-value">([0-9.,]+)<', html_y1)
        prod_match1 = re.search(r'Estimated Total Production</span>.*?<span[^>]*>([0-9.,]+)\s*MT', html_y1, re.S)
        dist_match1 = re.search(r'District Baseline Acreage</span>.*?<span[^>]*>([0-9.,]+)\s*ha', html_y1, re.S)

        ui_yield1 = float(val_match1.group(1).replace(",", "")) if val_match1 else None
        ui_prod1 = float(prod_match1.group(1).replace(",", "")) if prod_match1 else None
        ui_dist_area1 = float(dist_match1.group(1).replace(",", "")) if dist_match1 else None

        # Compare directly against raw XGBoost model
        direct_res = pe.predict_crop_yield("Rice", "Telangana", "Warangal", "Kharif", user_farm_area_ha=4.5)
        raw_xgb = joblib.load("ml_training/saved_models/yield_xgboost_regressor.joblib")
        X_direct = pd.DataFrame([direct_res["feature_vector"]])[pe.YIELD_FEATURE_COLS]
        raw_pred = round(float(max(0.0, raw_xgb.predict(X_direct)[0])), 2)

        ok1 = (ui_yield1 == raw_pred == round(direct_res["predicted_yield_mt_ha"], 2))
        record(1, "Crop Yield page calls real XGBoost inference service", ok1,
               f"UI={ui_yield1} MT/ha, Direct XGBoost={raw_pred} MT/ha")

        # Check 2: Change farmer cultivated area from 4.5 ha -> 100.0 ha and confirm yield & district acreage DO NOT change
        at_y.number_input(key="yield_area").set_value(100.0).run()
        at_y.button(key="yield_predict_btn").click().run()
        html_y2 = "\n".join(m.value for m in at_y.markdown)
        ui_yield2 = float(re.search(r'class="fs-result-value">([0-9.,]+)<', html_y2).group(1).replace(",", ""))
        ui_prod2 = float(re.search(r'Estimated Total Production</span>.*?<span[^>]*>([0-9.,]+)\s*MT', html_y2, re.S).group(1).replace(",", ""))
        ui_dist_area2 = float(re.search(r'District Baseline Acreage</span>.*?<span[^>]*>([0-9.,]+)\s*ha', html_y2, re.S).group(1).replace(",", ""))

        ok2 = (ui_yield1 == ui_yield2) and (ui_dist_area1 == ui_dist_area2 == 132447.0) and (ui_dist_area2 != 100.0)
        record(2, "Farmer cultivated area NOT passed as district Area_Hectares", ok2,
               f"4.5ha->Yield={ui_yield1}, 100ha->Yield={ui_yield2}, DistrictArea={ui_dist_area2} ha")

        # Check 3: Estimated production == predicted yield * cultivated area
        expected_prod1 = round(direct_res["predicted_yield_mt_ha"] * 4.5, 2)
        expected_prod2 = round(direct_res["predicted_yield_mt_ha"] * 100.0, 2)
        ok3 = (ui_prod1 == expected_prod1) and (ui_prod2 == expected_prod2)
        record(3, "Estimated production equals predicted yield * cultivated area", ok3,
               f"4.5ha: {ui_prod1}=={expected_prod1} MT; 100ha: {ui_prod2}=={expected_prod2} MT")

        # Check 4: Environmental advisory fields do not modify model predictions
        at_y.selectbox(key="yield_soil").select("Black (Regur)").run()
        at_y.selectbox(key="yield_irrigation").select("Rainfed Only").run()
        at_y.number_input(key="yield_fertilizer").set_value(350.0).run()
        at_y.number_input(key="yield_rainfall").set_value(2200.0).run()
        at_y.number_input(key="yield_temperature").set_value(41.5).run()
        at_y.button(key="yield_predict_btn").click().run()
        html_y3 = "\n".join(m.value for m in at_y.markdown)
        ui_yield3 = float(re.search(r'class="fs-result-value">([0-9.,]+)<', html_y3).group(1).replace(",", ""))
        ui_prod3 = float(re.search(r'Estimated Total Production</span>.*?<span[^>]*>([0-9.,]+)\s*MT', html_y3, re.S).group(1).replace(",", ""))
        ok4 = (ui_yield3 == ui_yield2) and (ui_prod3 == ui_prod2)
        record(4, "Environmental advisory fields do not modify model predictions", ok4,
               f"Before env change Yield={ui_yield2}/Prod={ui_prod2}; After extreme env change Yield={ui_yield3}/Prod={ui_prod3}")
    except Exception:
        record("1-4", "Yield checks", False, traceback.format_exc())

    # ── CHECKS 5, 6, 7: Price Page UI, Real LightGBM, Single-Date, Lag/Fallback ─
    try:
        def run_price():
            import pages.p3_price as ppage
            ppage.render()

        at_p = AppTest.from_function(run_price, default_timeout=30)
        at_p.run()
        at_p.button(key="price_example_btn").click().run()
        # Set explicit prediction date and predict with Lag-1
        test_date = datetime.date(2026, 4, 15)
        at_p.date_input(key="price_date").set_value(test_date).run()
        at_p.button(key="price_predict_btn").click().run()
        assert not at_p.exception, f"Price UI error: {at_p.exception}"

        html_p1 = "\n".join(m.value for m in at_p.markdown)
        p_val_match = re.search(r'class="fs-result-value">₹([0-9.,]+)<', html_p1)
        p_date_match = re.search(r'Prediction Date</span>.*?<span[^>]*>(\d{4}-\d{2}-\d{2})<', html_p1, re.S)
        ui_price1 = float(p_val_match.group(1).replace(",", "")) if p_val_match else None
        ui_date1 = p_date_match.group(1) if p_date_match else None

        # Compare directly against raw LightGBM model
        direct_p = pe.predict_crop_price(
            commodity="Onion", state="Maharashtra", district="Nashik", market="Lasalgaon",
            variety="Nasik", grade="FAQ", arrival_date=test_date,
            recent_modal_price=1850.0, days_since_last_arrival=1.0
        )
        raw_lgbm = joblib.load("ml_training/saved_models/price_lightgbm_regressor.joblib")
        fv_p = dict(direct_p["feature_vector"])
        for k in ["Lag_1_Price", "Days_Since_Last_Arrival", "Rolling_7D_Price", "Rolling_14D_Price", "Rolling_30D_Price", "Price_Ratio_30D"]:
            if fv_p[k] is None:
                fv_p[k] = np.nan
        X_p_direct = pd.DataFrame([fv_p])[pe.PRICE_FEATURE_COLS]
        raw_p_pred = round(float(max(0.0, raw_lgbm.predict(X_p_direct)[0])), 2)

        ok5 = (ui_price1 == raw_p_pred == round(direct_p["predicted_modal_price_rs_qtl"], 2))
        record(5, "Crop Price page calls real LightGBM inference service", ok5,
               f"UI=Rs.{ui_price1}/qtl, Direct LightGBM=Rs.{raw_p_pred}/qtl")

        # Check 6: Single specified arrival date only
        date_inputs_count = len(at_p.date_input)
        select_labels = [sb.label for sb in at_p.selectbox]
        has_horizon_widget = any("horizon" in lbl.lower() or "7 days" in lbl.lower() for lbl in select_labels)
        ok6 = (date_inputs_count == 1) and (not has_horizon_widget) and (ui_date1 == "2026-04-15")
        record(6, "Price predictions are for one specified arrival date only", ok6,
               f"date_inputs={date_inputs_count}, horizon_widget={has_horizon_widget}, displayed_date={ui_date1}")

        # Check 7: Lag features and fallback logic
        # With Lag-1 ON: verify rolling features weren't fabricated
        lag_on_ok = (
            direct_p["lag_feature_handling"]["has_lag_1"] is True
            and direct_p["feature_vector"]["Rolling_7D_Price"] is None
            and direct_p["feature_vector"]["Has_Rolling_14D"] is False
        )
        # Toggle Lag-1 OFF in UI: verify cold-start + District-Season-Commodity fallback displayed
        at_p.checkbox(key="price_has_lag").uncheck().run()
        at_p.button(key="price_predict_btn").click().run()
        warn_texts = [w.value for w in at_p.warning]
        html_p2 = "\n".join(m.value for m in at_p.markdown)
        ui_price_cold = float(re.search(r'class="fs-result-value">₹([0-9.,]+)<', html_p2).group(1).replace(",", ""))
        fallback_shown = any("Cold-Start & Fallback Mode Active" in w and "fallback median" in w.lower() for w in warn_texts)
        ok7 = lag_on_ok and fallback_shown and (ui_price_cold > 0) and (ui_price_cold != ui_price1)
        record(7, "Historical lag features and fallback logic work correctly", ok7,
               f"LagOnRolling7D=None, ColdStartPred=Rs.{ui_price_cold}/qtl, FallbackWarnShown={fallback_shown}")
    except Exception:
        record("5-7", "Price checks", False, traceback.format_exc())

    # ── CHECK 9: Model-loading errors and invalid inputs handled safely ────
    try:
        # 9a. Yield page invalid area=0
        at_y_inv = AppTest.from_function(run_yield, default_timeout=30).run()
        at_y_inv.number_input(key="yield_area").set_value(0.0).run()
        at_y_inv.button(key="yield_predict_btn").click().run()
        y_inv_ok = any("greater than zero" in e.value for e in at_y_inv.error)

        # 9b. Price page invalid Lag-1 = 0 when checked
        at_p_inv = AppTest.from_function(run_price, default_timeout=30).run()
        at_p_inv.number_input(key="price_modal_rate").set_value(0).run()
        at_p_inv.button(key="price_predict_btn").click().run()
        p_inv_ok = any("greater than" in e.value for e in at_p_inv.error)

        # 9c. Simulated Price model missing on Price page
        with patch("services.prediction_engine.PRICE_MODEL_PATH", "missing_price_model.joblib"):
            try:
                pe.load_price_model.clear()
            except Exception:
                pass
            try:
                at_p_err = AppTest.from_function(run_price, default_timeout=30).run()
                at_p_err.button(key="price_predict_btn").click().run()
                p_err_ok = (not at_p_err.exception) and any("Model Artifact Error" in e.value for e in at_p_err.error)
            finally:
                try:
                    pe.load_price_model.clear()
                except Exception:
                    pass

        # 9d. Simulated Yield model missing on Yield page
        with patch("services.prediction_engine.YIELD_MODEL_PATH", "missing_yield_model.joblib"):
            try:
                pe.load_yield_model.clear()
            except Exception:
                pass
            try:
                at_y_err = AppTest.from_function(run_yield, default_timeout=30).run()
                at_y_err.button(key="yield_predict_btn").click().run()
                y_err_ok = (not at_y_err.exception) and any("Model Artifact Error" in e.value for e in at_y_err.error)
            finally:
                try:
                    pe.load_yield_model.clear()
                except Exception:
                    pass

        ok9 = y_inv_ok and p_inv_ok and p_err_ok and y_err_ok
        record(9, "Model-loading errors and invalid inputs handled safely on both pages", ok9,
               f"y_inv={y_inv_ok}, p_inv={p_inv_ok}, p_model_err={p_err_ok}, y_model_err={y_err_ok}")
    except Exception:
        record(9, "Error handling checks", False, traceback.format_exc())

    # ── CHECK 10: Existing page design and navigation remain intact ─────────
    try:
        app_path = os.path.abspath("app.py")
        at_app = AppTest.from_file(app_path, default_timeout=30).run()
        assert not at_app.exception
        nav_keys = [
            "nav_Dashboard",
            "nav_Crop_Yield_Prediction",
            "nav_Crop_Price_Prediction",
            "nav_Market_Insights",
            "nav_Model_Analytics",
            "nav_Prediction_History",
            "nav_Reports",
            "nav_About_Project",
        ]
        nav_ok = True
        for nk in nav_keys:
            at_app.button(key=nk).click().run()
            if at_app.exception:
                nav_ok = False
                break
        record(10, "Existing page design and all 8 navigation routes remain intact", nav_ok,
               f"Tested all {len(nav_keys)} sidebar routes cleanly with zero exceptions")
    except Exception:
        record(10, "Navigation check", False, traceback.format_exc())

    passed = sum(1 for c in checks if c[2] == "PASS")
    failed = sum(1 for c in checks if c[2] == "FAIL")
    print("\n" + "=" * 80)
    print(f"FINAL VERIFICATION SUMMARY: {passed}/{len(checks)} CHECKS PASSED, {failed} FAILED")
    print("=" * 80)


if __name__ == "__main__":
    main()
