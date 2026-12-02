import os
import sys
import json
import traceback
import datetime
from unittest.mock import patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from services import prediction_engine as pe
from streamlit.testing.v1 import AppTest


def run_all_tests():
    print("=" * 80)
    print("FARMSATHI PRO: PHASE 4 STEP 3 INTEGRATION TEST SUITE")
    print("=" * 80)

    results = {"passed": 0, "failed": 0, "cases": []}

    def record(name, ok, detail=""):
        if ok:
            results["passed"] += 1
            print(f"  [PASS] {name} -> {detail}")
        else:
            results["failed"] += 1
            print(f"  [FAIL] {name} -> {detail}")
        results["cases"].append({"name": name, "status": "PASS" if ok else "FAIL", "detail": str(detail)})

    # ── SECTION A: BACKEND INFERENCE & EDGE CASES ─────────────────
    print("\n--- Section A: Yield Service Valid, Unknown & Invalid Tests ---")
    try:
        # 1. Valid Rice (Telangana, Warangal) — verifies case-insensitive District_Code match
        r1 = pe.predict_crop_yield("Rice", "Telangana", "Warangal", "Kharif", user_farm_area_ha=4.5)
        ok1 = (
            r1["predicted_yield_mt_ha"] > 0
            and r1["encoding_audit"]["is_known_district"] is True
            and r1["area_mapping"]["district_acreage_used_ha"] > 1000
            and r1["total_farm_production_mt"] == round(r1["predicted_yield_mt_ha"] * 4.5, 2)
        )
        record("Valid Yield: Rice, Telangana, Warangal (case-safe + macro area separation)", ok1,
               f"Yield={r1['predicted_yield_mt_ha']} MT/ha, Prod={r1['total_farm_production_mt']} MT, DistArea={r1['area_mapping']['district_acreage_used_ha']} ha")

        # 2. Valid Cotton(lint) — verifies Crop_Group_Code ('Fiber Crops') is encoded properly (not -1)
        r2 = pe.predict_crop_yield("Cotton(lint)", "Maharashtra", "Nagpur", "Kharif", user_farm_area_ha=2.0)
        ok2 = r2["feature_vector"]["Crop_Group_Code"] != -1 and r2["predicted_yield_mt_ha"] > 0
        record("Valid Yield: Cotton(lint) Fiber Crops encoding", ok2,
               f"Crop_Group_Code={r2['feature_vector']['Crop_Group_Code']}, Yield={r2['predicted_yield_mt_ha']} MT/ha")

        # 3. Unknown State & Unknown District -> safe -1 encoding + national crop fallback
        r3 = pe.predict_crop_yield("Wheat", "Atlantis", "Unknownville", "Rabi", user_farm_area_ha=3.0)
        ok3 = (
            r3["encoding_audit"]["is_known_state"] is False
            and r3["encoding_audit"]["is_known_district"] is False
            and r3["area_mapping"]["mapping_source"] == "NATIONAL_CROP_MEDIAN_DISTRICT_ACREAGE_FALLBACK"
            and r3["predicted_yield_mt_ha"] > 0
        )
        record("Unknown State & District safe fallback", ok3,
               f"Fallback={r3['area_mapping']['mapping_source']}, Yield={r3['predicted_yield_mt_ha']} MT/ha")

        # 4. Unknown Crop -> ValueError
        try:
            pe.predict_crop_yield("Avocado", "Maharashtra", "Nashik", "Kharif", user_farm_area_ha=1.0)
            record("Unknown Crop raises ValueError", False, "No ValueError raised")
        except ValueError as ve:
            record("Unknown Crop raises ValueError", True, str(ve)[:90])

        # 5. Invalid Area <= 0 -> ValueError
        try:
            pe.predict_crop_yield("Rice", "Telangana", "Warangal", "Kharif", user_farm_area_ha=0.0)
            record("Zero Farm Area raises ValueError", False, "No ValueError raised")
        except ValueError as ve:
            record("Zero Farm Area raises ValueError", True, str(ve)[:90])

        # 6. Empty State/District -> ValueError
        try:
            pe.predict_crop_yield("Rice", "  ", "Warangal", "Kharif", user_farm_area_ha=2.0)
            record("Empty State raises ValueError", False, "No ValueError raised")
        except ValueError as ve:
            record("Empty State raises ValueError", True, str(ve)[:90])

    except Exception:
        record("Yield service tests", False, traceback.format_exc())

    print("\n--- Section B: Price Service Valid, Missing Lag, Unknown & Invalid Tests ---")
    try:
        # 7. Valid Price with Lag-1 only (verifies Rolling features are NOT fabricated!)
        p1 = pe.predict_crop_price(
            commodity="Onion",
            state="Maharashtra",
            district="Nashik",
            market="Lasalgaon APMC",
            variety="Nasik",
            grade="FAQ",
            arrival_date=datetime.date(2026, 4, 15),
            recent_modal_price=1850.0,
            days_since_last_arrival=2.0,
        )
        fv = p1["feature_vector"]
        ok_p1 = (
            p1["is_known_market"] is True
            and p1["market_normalized"] == "Lasalgaon"
            and fv["Lag_1_Price"] == 1850.0
            and fv["Days_Since_Last_Arrival"] == 2.0
            and fv["Rolling_7D_Price"] is None
            and fv["Rolling_14D_Price"] is None
            and fv["Rolling_30D_Price"] is None
            and fv["Has_Lag_1"] is True
            and fv["Has_Rolling_14D"] is False
            and p1["predicted_modal_price_rs_qtl"] > 0
        )
        record("Valid Price with Lag-1 + APMC normalization + zero rolling fabrication", ok_p1,
               f"Pred=Rs.{p1['predicted_modal_price_rs_qtl']}/qtl, Rolling_7D={fv['Rolling_7D_Price']}")

        # 8. Missing historical lag features with training fallback available
        p2 = pe.predict_crop_price(
            commodity="Onion",
            state="Maharashtra",
            district="Nashik",
            market="Lasalgaon",
            arrival_date=datetime.date(2026, 2, 10),
            recent_modal_price=None,
        )
        ok_p2 = (
            p2["lag_feature_handling"]["has_lag_1"] is False
            and p2["feature_vector"]["Lag_1_Price"] is None
            and p2["lag_feature_handling"]["fallback_available"] is True
            and p2["lag_feature_handling"]["fallback_median_price_rs_qtl"] > 0
            and p2["predicted_modal_price_rs_qtl"] > 0
        )
        record("Missing Lag-1 -> Native NaN + District-Season-Commodity fallback", ok_p2,
               f"ColdStartPred=Rs.{p2['predicted_modal_price_rs_qtl']}/qtl, Fallback=Rs.{p2['lag_feature_handling']['fallback_median_price_rs_qtl']}/qtl")

        # 9. Unknown State, District, Market & missing lag (no fallback match)
        p3 = pe.predict_crop_price(
            commodity="Wheat",
            state="UnknownState",
            district="UnknownDistrict",
            market="UnknownMandi APMC",
            arrival_date=datetime.date(2026, 3, 15),
            recent_modal_price=None,
        )
        ok_p3 = (
            p3["encoding_audit"]["is_known_state"] is False
            and p3["encoding_audit"]["is_known_district"] is False
            and p3["encoding_audit"]["is_known_market"] is False
            and p3["lag_feature_handling"]["fallback_available"] is False
            and p3["predicted_modal_price_rs_qtl"] > 0
        )
        record("Unknown State/District/Market & no fallback -> safe cold-start", ok_p3,
               f"ColdStartPred=Rs.{p3['predicted_modal_price_rs_qtl']}/qtl, FallbackAvail={p3['lag_feature_handling']['fallback_available']}")

        # 10. Unknown Commodity -> ValueError
        try:
            pe.predict_crop_price("Saffron", "Maharashtra", "Nashik", "Lasalgaon")
            record("Unknown Commodity raises ValueError", False, "No ValueError raised")
        except ValueError as ve:
            record("Unknown Commodity raises ValueError", True, str(ve)[:90])

        # 11. Negative Modal Price -> ValueError
        try:
            pe.predict_crop_price("Onion", "Maharashtra", "Nashik", "Lasalgaon", recent_modal_price=-100.0)
            record("Negative benchmark price raises ValueError", False, "No ValueError raised")
        except ValueError as ve:
            record("Negative benchmark price raises ValueError", True, str(ve)[:90])

        # 12. Invalid ISO date -> ValueError
        try:
            pe.predict_crop_price("Onion", "Maharashtra", "Nashik", "Lasalgaon", arrival_date="not-a-date")
            record("Invalid arrival date raises ValueError", False, "No ValueError raised")
        except ValueError as ve:
            record("Invalid arrival date raises ValueError", True, str(ve)[:90])

        # 13. Empty Market -> ValueError
        try:
            pe.predict_crop_price("Onion", "Maharashtra", "Nashik", "  ")
            record("Empty Market raises ValueError", False, "No ValueError raised")
        except ValueError as ve:
            record("Empty Market raises ValueError", True, str(ve)[:90])

    except Exception:
        record("Price service tests", False, traceback.format_exc())

    # ── SECTION B: STREAMLIT APPTEST UI INTEGRATION TESTS ─────────
    print("\n--- Section C: Streamlit AppTest Page Integration Tests ---")

    # Test Yield Page via AppTest
    try:
        def run_yield_page():
            import pages.p2_yield as ypage
            ypage.render()

        at_y = AppTest.from_function(run_yield_page, default_timeout=30)
        at_y.run()
        assert not at_y.exception, f"Initial yield render exception: {at_y.exception}"

        # Load Example Data and Predict
        at_y.button(key="yield_example_btn").click().run()
        assert not at_y.exception, f"Example click exception: {at_y.exception}"
        at_y.button(key="yield_predict_btn").click().run()
        assert not at_y.exception, f"Predict click exception: {at_y.exception}"

        succ_msgs = [s.value for s in at_y.success]
        ok_ui_y = any("XGBoost Model" in m for m in succ_msgs)
        record("AppTest Yield Page: Valid prediction renders ML success card", ok_ui_y, succ_msgs)

        # Test invalid area = 0 in UI
        at_y.number_input(key="yield_area").set_value(0.0).run()
        at_y.button(key="yield_predict_btn").click().run()
        err_msgs = [e.value for e in at_y.error]
        ok_ui_y_err = any("greater than zero" in m for m in err_msgs)
        record("AppTest Yield Page: Area=0 shows validation error", ok_ui_y_err, err_msgs)

        # Test unknown crop via Custom Input in UI
        at_y.number_input(key="yield_area").set_value(2.5).run()
        at_y.selectbox(key="yield_crop").select("Other (Custom Input)").run()
        at_y.text_input(key="yield_custom_crop").set_value("Dragonfruit").run()
        at_y.button(key="yield_predict_btn").click().run()
        err_msgs2 = [e.value for e in at_y.error]
        ok_ui_y_unk = any("Unsupported crop" in m for m in err_msgs2)
        record("AppTest Yield Page: Unsupported custom crop shows clear error", ok_ui_y_unk, err_msgs2)
    except Exception:
        record("AppTest Yield Page", False, traceback.format_exc())

    # Test Price Page via AppTest
    try:
        def run_price_page():
            import pages.p3_price as ppage
            ppage.render()

        at_p = AppTest.from_function(run_price_page, default_timeout=30)
        at_p.run()
        assert not at_p.exception, f"Initial price render exception: {at_p.exception}"

        # Valid prediction with Lag-1
        at_p.button(key="price_example_btn").click().run()
        at_p.button(key="price_predict_btn").click().run()
        assert not at_p.exception, f"Price predict exception: {at_p.exception}"
        p_succ = [s.value for s in at_p.success]
        ok_ui_p1 = any("Primary LightGBM Model" in m for m in p_succ)
        record("AppTest Price Page: Valid Lag-1 prediction renders Primary LightGBM", ok_ui_p1, p_succ)

        # Missing Lag-1 (Cold-start + Fallback explanation)
        at_p.checkbox(key="price_has_lag").uncheck().run()
        at_p.button(key="price_predict_btn").click().run()
        assert not at_p.exception, f"Cold start predict exception: {at_p.exception}"
        p_warn = [w.value for w in at_p.warning]
        ok_ui_p2 = any("Cold-Start & Fallback Mode Active" in m for m in p_warn)
        record("AppTest Price Page: Missing Lag-1 triggers Cold-Start & Fallback explanation", ok_ui_p2, p_warn)

        # Unseen Custom Market test in UI
        at_p.selectbox(key="price_market").select("Other (Custom Input)").run()
        at_p.text_input(key="price_custom_market").set_value("New Village APMC").run()
        at_p.button(key="price_predict_btn").click().run()
        assert not at_p.exception
        p_info = [i.value for i in at_p.info]
        ok_ui_p3 = any("Unseen Location Notice" in m for m in p_info)
        record("AppTest Price Page: Unseen custom market shows Unseen Location Notice", ok_ui_p3, p_info[-1] if p_info else "")

        # Model loading / inference error simulation in UI (Yield & Price pages)
        with patch("services.prediction_engine.YIELD_MODEL_PATH", "nonexistent_yield_model.joblib"):
            try:
                pe.load_yield_model.clear()
            except Exception:
                pass
            try:
                at_y_err = AppTest.from_function(run_yield_page, default_timeout=30)
                at_y_err.run()
                at_y_err.button(key="yield_predict_btn").click().run()
                y_err_msgs = [e.value for e in at_y_err.error]
                ok_y_err = any("Model Artifact Error" in m or "Missing required" in m for m in y_err_msgs)
                record("AppTest Yield Page: Simulated missing model renders UI error cleanly", ok_y_err, y_err_msgs)
            finally:
                try:
                    pe.load_yield_model.clear()
                except Exception:
                    pass

        # Full App Entry Test (app.py) + sidebar navigation to Yield & Price pages
        app_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app.py"))
        at_app = AppTest.from_file(app_path, default_timeout=30)
        at_app.run()
        assert not at_app.exception, f"app.py boot exception: {at_app.exception}"
        at_app.button(key="nav_Crop_Yield_Prediction").click().run()
        assert not at_app.exception, f"Navigation to Yield exception: {at_app.exception}"
        at_app.button(key="nav_Crop_Price_Prediction").click().run()
        assert not at_app.exception, f"Navigation to Price exception: {at_app.exception}"
        record("AppTest full app.py boot + navigation to Yield & Price pages", True, "Loaded Dashboard, Yield, and Price cleanly")

    except Exception:
        record("AppTest Price / Full App", False, traceback.format_exc())

    print("\n" + "=" * 80)
    print(f"PHASE 4 STEP 3 TEST SUMMARY: {results['passed']} PASSED, {results['failed']} FAILED")
    print("=" * 80)
    return results


if __name__ == "__main__":
    res = run_all_tests()
    with open("ml_training/results/temp_phase4_step3_tests.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
