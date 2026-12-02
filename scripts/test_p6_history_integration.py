import os
import sys
import pathlib
import tempfile
import datetime
import traceback

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
os.environ["FARMSATHI_TEST_MODE"] = "1"

from streamlit.testing.v1 import AppTest
from services import history_service as hs


def run_tests():
    print("=" * 80)
    print("FARMSATHI PRO: PHASE 4 STEP 4.3A — PREDICTION HISTORY UI TESTS")
    print("=" * 80)

    results = []

    def record(name, ok, detail=""):
        status = "PASS" if ok else "FAIL"
        results.append((name, status, detail))
        print(f"  [{status}] {name} -> {detail}")

    # ── TEST 1: Static Audit (Zero sample_data / mock dependencies) ──
    try:
        src = pathlib.Path("pages/p6_history.py").read_text(encoding="utf-8")
        forbidden = ["sample_data", "get_prediction_history", "demo_banner", "ph_history"]
        found = [tok for tok in forbidden if tok in src]
        ok1 = len(found) == 0
        record("1. Static audit: zero sample_data or mock history dependencies", ok1, f"forbidden_found={found}")
    except Exception:
        record("1. Static audit", False, traceback.format_exc())

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "p6_test.db")
        hs.init_history_db(db_path)

        def run_history_ui():
            import pages.p6_history as hpage
            hpage.render()

        # ── TEST 2: Empty Database State ──────────────────────────
        try:
            at_empty = AppTest.from_function(run_history_ui, default_timeout=30)
            at_empty.session_state["_history_db_path"] = db_path
            at_empty.run()
            assert not at_empty.exception, f"Empty DB exception: {at_empty.exception}"

            html_empty = "\n".join(m.value for m in at_empty.markdown)
            has_empty_msg = "No Predictions Recorded Yet" in html_empty
            has_zero_kpi = ">0<" in html_empty
            has_tables = len(at_empty.dataframe) == 0
            has_nav_btns = any(b.key == "ph_empty_yield_nav" for b in at_empty.button) and any(
                b.key == "ph_empty_price_nav" for b in at_empty.button
            )
            ok2 = has_empty_msg and has_zero_kpi and has_tables and has_nav_btns
            record(
                "2. Empty database displays clean empty state and zero fake rows",
                ok2,
                f"empty_msg={has_empty_msg}, zero_kpi={has_zero_kpi}, tables={len(at_empty.dataframe)}",
            )
        except Exception:
            record("2. Empty database state", False, traceback.format_exc())

        # ── TEST 3: Populated Database & Required Columns ─────────
        try:
            hs.insert_prediction(
                prediction_type="Yield",
                crop="Rice",
                state="Telangana",
                district="Warangal",
                market=None,
                prediction_date="2026-11-20",
                predicted_value=3.10,
                unit="MT/ha",
                model_name="XGBoost Regressor (hist binning, depth=8)",
                db_path=db_path,
            )
            hs.insert_prediction(
                prediction_type="Price",
                crop="Onion",
                state="Maharashtra",
                district="Nashik",
                market="Lasalgaon",
                prediction_date="2026-12-01",
                predicted_value=1667.67,
                unit="₹/quintal",
                model_name="LightGBM Regressor (native NaN handling, lr=0.08)",
                db_path=db_path,
            )

            at_pop = AppTest.from_function(run_history_ui, default_timeout=30)
            at_pop.session_state["_history_db_path"] = db_path
            at_pop.run()
            assert not at_pop.exception, f"Populated DB exception: {at_pop.exception}"

            df_all_ui = at_pop.dataframe[0].value
            expected_cols = [
                "Prediction ID", "Type", "Crop", "State", "District", "Market",
                "Prediction Date", "Predicted Value", "Unit", "Model Name", "Submitted At",
            ]
            cols_ok = all(c in df_all_ui.columns for c in expected_cols)
            rows_ok = len(df_all_ui) == 2
            yield_mkt_ok = df_all_ui[df_all_ui["Type"] == "Yield"]["Market"].iloc[0] == "—"
            price_mkt_ok = df_all_ui[df_all_ui["Type"] == "Price"]["Market"].iloc[0] == "Lasalgaon"

            ok3 = cols_ok and rows_ok and yield_mkt_ok and price_mkt_ok
            record(
                "3. Populated SQLite records & all required columns displayed",
                ok3,
                f"rows={len(df_all_ui)}, cols_ok={cols_ok}, yield_mkt={yield_mkt_ok}, price_mkt={price_mkt_ok}",
            )

            # ── TEST 4: Filters (Type, Crop, Date Range, Search) ──
            # Filter by Type = Price
            at_pop.selectbox(key="ph_filter_type").select("Price").run()
            df_type_price = at_pop.dataframe[0].value
            ok_type = len(df_type_price) == 1 and df_type_price["Crop"].iloc[0] == "Onion"

            # Reset Type=All, Filter by Crop = Rice
            at_pop.selectbox(key="ph_filter_type").select("All").run()
            at_pop.selectbox(key="ph_filter_crop").select("Rice").run()
            df_crop_rice = at_pop.dataframe[0].value
            ok_crop = len(df_crop_rice) == 1 and df_crop_rice["District"].iloc[0] == "Warangal"

            # Reset Crop=All, Filter by Date Range (2026-11-25 to 2026-12-05 -> only Onion)
            at_pop.selectbox(key="ph_filter_crop").select("All").run()
            at_pop.date_input(key="ph_date_from").set_value(datetime.date(2026, 11, 25)).run()
            at_pop.date_input(key="ph_date_to").set_value(datetime.date(2026, 12, 5)).run()
            df_date = at_pop.dataframe[0].value
            ok_date = len(df_date) == 1 and df_date["Crop"].iloc[0] == "Onion"

            # Reset Date Range, Search by 'Warangal'
            at_pop.date_input(key="ph_date_from").set_value(datetime.date(2026, 11, 20)).run()
            at_pop.text_input(key="ph_search_query").set_value("Warangal").run()
            df_search = at_pop.dataframe[0].value
            ok_search = len(df_search) == 1 and df_search["Crop"].iloc[0] == "Rice"

            ok4 = ok_type and ok_crop and ok_date and ok_search
            record(
                "4. Filters (Type, Crop, Date Range, Search) filter records accurately",
                ok4,
                f"type={ok_type}, crop={ok_crop}, date={ok_date}, search={ok_search}",
            )

            # ── TEST 5: Refresh Control Picks Up New DB Records ───
            at_pop.text_input(key="ph_search_query").set_value("").run()
            hs.insert_prediction(
                prediction_type="Yield",
                crop="Wheat",
                state="Punjab",
                district="Ludhiana",
                prediction_date="2026-12-01",
                predicted_value=4.52,
                unit="MT/ha",
                model_name="XGBoost Regressor",
                db_path=db_path,
            )
            at_pop.button(key="ph_refresh_btn").click().run()
            assert not at_pop.exception
            df_refreshed = at_pop.dataframe[0].value
            ok5 = len(df_refreshed) == 3 and df_refreshed["Crop"].iloc[0] == "Wheat"
            record("5. Refresh control reloads newly persisted SQLite records", ok5, f"refreshed_rows={len(df_refreshed)}")

            # ── TEST 6: Clear History Confirmation Flow ───────────
            at_pop.button(key="ph_clear_trigger").click().run()
            at_pop.button(key="ph_clear_confirm").click().run()
            assert not at_pop.exception
            counts_after_clear = hs.get_prediction_counts(db_path)["total"]
            html_after_clear = "\n".join(m.value for m in at_pop.markdown)
            ok6 = counts_after_clear == 0 and ("No Predictions Recorded Yet" in html_after_clear)
            record("6. Clear Stored History deletes SQLite rows and shows empty state", ok6, f"db_count={counts_after_clear}")
        except Exception:
            record("3-6. Populated DB / Filters / Refresh / Clear", False, traceback.format_exc())

        # ── TEST 7: Corrupted Database Error Handling ─────────────
        try:
            bad_db = os.path.join(tmpdir, "corrupted_p6.db")
            with open(bad_db, "w", encoding="utf-8") as f:
                f.write("CORRUPT BYTES")

            at_err = AppTest.from_function(run_history_ui, default_timeout=30)
            at_err.session_state["_history_db_path"] = bad_db
            at_err.run()
            assert not at_err.exception, f"Unhandled exception on corrupt DB: {at_err.exception}"
            err_msgs = [e.value for e in at_err.error]
            ok7 = any("Database Error" in m for m in err_msgs)
            record("7. Corrupted SQLite database renders graceful st.error", ok7, err_msgs)
        except Exception:
            record("7. Corrupt DB error handling", False, traceback.format_exc())

    # ── TEST 8: Full app.py Navigation to Prediction History ──────
    try:
        app_path = os.path.abspath("app.py")
        at_app = AppTest.from_file(app_path, default_timeout=30).run()
        at_app.button(key="nav_Prediction_History").click().run()
        ok8 = len(at_app.exception) == 0
        record("8. Full app.py sidebar navigation to Prediction History", ok8, f"exceptions={len(at_app.exception)}")
    except Exception:
        record("8. App navigation", False, traceback.format_exc())

    passed = sum(1 for r in results if r[1] == "PASS")
    failed = sum(1 for r in results if r[1] == "FAIL")
    print("\n" + "=" * 80)
    print(f"PHASE 4 STEP 4.3A TEST SUMMARY: {passed}/{len(results)} PASSED, {failed} FAILED")
    print("=" * 80)


if __name__ == "__main__":
    run_tests()
