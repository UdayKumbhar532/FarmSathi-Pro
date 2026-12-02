import os
import sys
import re
import pathlib
import tempfile
import traceback

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
os.environ["FARMSATHI_TEST_MODE"] = "1"

from streamlit.testing.v1 import AppTest
from services import history_service as hs
from services import dashboard_service as ds


def run_tests():
    print("=" * 80)
    print("FARMSATHI PRO: PHASE 4 STEP 4.3B — DASHBOARD INTEGRATION TESTS")
    print("=" * 80)

    results = []

    def record(name, ok, detail=""):
        status = "PASS" if ok else "FAIL"
        results.append((name, status, detail))
        print(f"  [{status}] {name} -> {detail}")

    # ── TEST 0: Static Check (Zero sample_data / fake KPIs) ───────
    try:
        src = pathlib.Path("pages/p1_dashboard.py").read_text(encoding="utf-8")
        forbidden = [
            "sample_data", "DASHBOARD_STATS", "get_crop_production_data",
            "get_yield_comparison", "get_monthly_price_data", "get_prediction_history",
            "demo_banner", "3.42 t/ha", "₹2,450/qtl", '"836"', "4 ML Models",
        ]
        found = [tok for tok in forbidden if tok in src]
        record("0. Static audit: zero sample_data or mock metrics remain", len(found) == 0, f"forbidden={found}")
    except Exception:
        record("0. Static audit", False, traceback.format_exc())

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "dash_test.db")
        hs.init_history_db(db_path)

        def run_dash():
            import pages.p1_dashboard as dpage
            dpage.render()

        # ── TEST 1: Dashboard with Empty History ──────────────────
        try:
            at = AppTest.from_function(run_dash, default_timeout=30)
            at.session_state["_history_db_path"] = db_path
            at.run()
            assert not at.exception, f"Empty dashboard exception: {at.exception}"

            html = "\n".join(m.value for m in at.markdown)
            # Extract metric_row stat values
            stat_vals = re.findall(r'class="fs-stat-value">([^<]+)<', html)
            empty_activity = "No Recent Predictions Yet" in html
            timeline_empty = any("timeline will appear automatically" in i.value for i in at.info)

            ok1 = (stat_vals[:4] == ["0", "0", "0", "9 Crops"]) and empty_activity and timeline_empty
            record("1. Dashboard with empty history", ok1, f"kpis={stat_vals[:4]}, empty_activity={empty_activity}")
        except Exception:
            record("1. Empty history dashboard", False, traceback.format_exc())

        # ── TEST 2: Dashboard with Yield Records ──────────────────
        try:
            hs.insert_prediction(
                prediction_type="Yield",
                crop="Rice",
                state="Telangana",
                district="Warangal",
                market=None,
                prediction_date="2026-12-01",
                predicted_value=3.10,
                unit="MT/ha",
                model_name="XGBoost Regressor",
                db_path=db_path,
            )
            at_y = AppTest.from_function(run_dash, default_timeout=30)
            at_y.session_state["_history_db_path"] = db_path
            at_y.run()
            assert not at_y.exception

            html_y = "\n".join(m.value for m in at_y.markdown)
            stat_vals_y = re.findall(r'class="fs-stat-value">([^<]+)<', html_y)
            has_rice_act = ("Rice" in html_y and "Warangal, Telangana" in html_y and "3.10 MT/ha" in html_y)
            ok2 = (stat_vals_y[:4] == ["1", "1", "0", "9 Crops"]) and has_rice_act
            record("2. Dashboard with yield records", ok2, f"kpis={stat_vals_y[:4]}, recent_rice={has_rice_act}")
        except Exception:
            record("2. Yield records dashboard", False, traceback.format_exc())

        # ── TEST 3, 4, 5: Dashboard with Price Records, KPIs, Recent Activity ─
        try:
            hs.insert_prediction(
                prediction_type="Price",
                crop="Onion",
                state="Maharashtra",
                district="Nashik",
                market="Lasalgaon",
                prediction_date="2026-12-01",
                predicted_value=1667.67,
                unit="₹/quintal",
                model_name="LightGBM Regressor",
                db_path=db_path,
            )
            at_p = AppTest.from_function(run_dash, default_timeout=30)
            at_p.session_state["_history_db_path"] = db_path
            at_p.run()
            assert not at_p.exception

            html_p = "\n".join(m.value for m in at_p.markdown)
            stat_vals_p = re.findall(r'class="fs-stat-value">([^<]+)<', html_p)
            has_onion_act = ("Onion" in html_p and "Lasalgaon (Nashik, Maharashtra)" in html_p and "1,667.67 ₹/quintal" in html_p)
            ok345 = (stat_vals_p[:4] == ["2", "1", "1", "9 Crops"]) and has_onion_act
            record("3-5. Price records, KPI calculations & Recent Activity", ok345, f"kpis={stat_vals_p[:4]}, onion_act={has_onion_act}")
        except Exception:
            record("3-5. Price/KPI/Activity", False, traceback.format_exc())

        # ── TEST 6: Genuine Chart Data Verification ───────────────
        try:
            # Verify dashboard service & rendered selectbox crops match 9 real crops
            y_stats = ds.get_crop_yield_statistics()
            p_stats = ds.get_mandi_price_summaries()
            sb_crops = at_p.selectbox(key="dash_price_crop").options
            ok6 = (
                len(y_stats["yield_by_crop"]) == 9
                and len(p_stats["commodity_summary"]) == 9
                and set(sb_crops) == {"Rice", "Wheat", "Maize", "Cotton", "Soyabean", "Arhar/Tur", "Potato", "Onion", "Tomato"}
                and not any(bad in sb_crops for bad in ["Chilli", "Groundnut", "Banana"])
            )
            record("6. Genuine chart datasets & 9-crop monthly trend options", ok6, f"yield_crops=9, price_crops=9, dropdown={len(sb_crops)}")
        except Exception:
            record("6. Genuine chart data", False, traceback.format_exc())

        # ── TEST 7: Refresh After a New Live Prediction ───────────
        try:
            # Run a real Yield prediction via p2_yield.py into the same SQLite DB
            def run_yield_and_check():
                import pages.p2_yield as ypage
                ypage.render()

            at_live_y = AppTest.from_function(run_yield_and_check, default_timeout=30)
            at_live_y.session_state["_history_db_path"] = db_path
            at_live_y.run()
            at_live_y.button(key="yield_example_btn").click().run()
            at_live_y.selectbox(key="yield_crop").select("Wheat").run()
            at_live_y.button(key="yield_predict_btn").click().run()
            assert not at_live_y.exception

            # Re-render Dashboard -> must immediately show Total=3, Yield=2, Price=1 and Wheat in recent activity!
            at_dash_refresh = AppTest.from_function(run_dash, default_timeout=30)
            at_dash_refresh.session_state["_history_db_path"] = db_path
            at_dash_refresh.run()
            html_ref = "\n".join(m.value for m in at_dash_refresh.markdown)
            stat_vals_ref = re.findall(r'class="fs-stat-value">([^<]+)<', html_ref)
            wheat_first = "Wheat" in html_ref
            ok7 = (stat_vals_ref[:4] == ["3", "2", "1", "9 Crops"]) and wheat_first
            record("7. Dashboard refreshes immediately after new live prediction", ok7, f"kpis_after={stat_vals_ref[:4]}, wheat_present={wheat_first}")
        except Exception:
            record("7. Live refresh", False, traceback.format_exc())

        # ── TEST 8: Missing Dataset Handling ──────────────────────
        try:
            at_miss = AppTest.from_function(run_dash, default_timeout=30)
            at_miss.session_state["_history_db_path"] = db_path
            at_miss.session_state["_yield_parquet_path"] = os.path.join(tmpdir, "missing_yield.parquet")
            at_miss.session_state["_price_parquet_path"] = os.path.join(tmpdir, "missing_price.parquet")
            at_miss.run()
            assert not at_miss.exception, f"Missing dataset crashed dashboard: {at_miss.exception}"
            err_texts = [e.value for e in at_miss.error]
            has_y_err = any("Crop Yield Dataset Error" in e for e in err_texts)
            has_p_err = any("Mandi Price Dataset Error" in e for e in err_texts)
            ok8 = has_y_err and has_p_err
            record("8. Missing dataset renders safe st.error without crashing", ok8, f"yield_err={has_y_err}, price_err={has_p_err}")
        except Exception:
            record("8. Missing dataset handling", False, traceback.format_exc())

        # ── TEST 9: Database Error Handling ───────────────────────
        try:
            bad_db = os.path.join(tmpdir, "corrupt_dash.db")
            with open(bad_db, "w", encoding="utf-8") as f:
                f.write("CORRUPT DB CONTENT")
            at_db_err = AppTest.from_function(run_dash, default_timeout=30)
            at_db_err.session_state["_history_db_path"] = bad_db
            at_db_err.run()
            assert not at_db_err.exception, f"Corrupt DB crashed dashboard: {at_db_err.exception}"
            err_texts = [e.value for e in at_db_err.error]
            has_db_err = any("Database Error" in e for e in err_texts)
            record("9. Corrupted SQLite DB renders safe st.error while keeping layout intact", has_db_err, err_texts[:1])
        except Exception:
            record("9. DB error handling", False, traceback.format_exc())

    # ── TEST 10: Full Streamlit Navigation (Sidebar + Quick Actions) ─
    try:
        app_path = os.path.abspath("app.py")
        at_app = AppTest.from_file(app_path, default_timeout=30).run()
        assert not at_app.exception

        # Test Quick Action button on Dashboard -> Yield page
        at_app.button(key="qa_Crop_Yield_Prediction").click().run()
        assert not at_app.exception and at_app.session_state["current_page"] == "Crop_Yield_Prediction"

        # Test all 8 sidebar routes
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
        all_clean = True
        for nk in nav_keys:
            at_app.button(key=nk).click().run()
            if at_app.exception:
                all_clean = False
                break
        record("10. Full Streamlit navigation (Quick Actions + all 8 sidebar routes)", all_clean, f"routes_verified={len(nav_keys)}")
    except Exception:
        record("10. Full Streamlit navigation", False, traceback.format_exc())

    passed = sum(1 for r in results if r[1] == "PASS")
    failed = sum(1 for r in results if r[1] == "FAIL")
    print("\n" + "=" * 80)
    print(f"PHASE 4 STEP 4.3B TEST SUMMARY: {passed}/{len(results)} PASSED, {failed} FAILED")
    print("=" * 80)


if __name__ == "__main__":
    run_tests()
