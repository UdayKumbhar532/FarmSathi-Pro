import os
import sys
import io
import csv
import pathlib
import tempfile
import datetime
import traceback

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
os.environ["FARMSATHI_TEST_MODE"] = "1"

import pandas as pd
from streamlit.testing.v1 import AppTest
from services import history_service as hs
from services import dashboard_service as ds
import pages.p7_reports as rpage


def run_tests():
    print("=" * 80)
    print("FARMSATHI PRO: PHASE 4 STEP 4.3D — REPORTS INTEGRATION TESTS")
    print("=" * 80)

    results = []

    def record(name, ok, detail=""):
        status = "PASS" if ok else "FAIL"
        results.append((name, status, detail))
        print(f"  [{status}] {name} -> {detail}")

    # ── TEST 0: Static Audit ──────────────────────────────────────
    try:
        src = pathlib.Path("pages/p7_reports.py").read_text(encoding="utf-8")
        forbidden = [
            "sample_data", "demo_banner", "SAMPLE_YIELD_RESULTS",
            "SAMPLE_PRICE_RESULTS", "get_price_forecast",
            "YIELD_MODEL_METRICS", "PRICE_MODEL_METRICS",
        ]
        found = [tok for tok in forbidden if tok in src]
        record("0. Static audit: zero sample_data or mock report generators remain", len(found) == 0, f"forbidden={found}")
    except Exception:
        record("0. Static audit", False, traceback.format_exc())

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "rep_test.db")
        hs.init_history_db(db_path)

        def run_reports():
            import pages.p7_reports as rpage_inner
            rpage_inner.render()

        # ── TEST 7A: Empty Database Handling ──────────────────────
        try:
            at_empty = AppTest.from_function(run_reports, default_timeout=30)
            at_empty.session_state["_history_db_path"] = db_path
            at_empty.run()
            assert not at_empty.exception, f"Empty DB exception: {at_empty.exception}"

            info_msgs = [i.value for i in at_empty.info]
            no_yield_info = any("No Crop Yield predictions" in m for m in info_msgs)
            no_price_info = any("No Crop Price predictions" in m for m in info_msgs)
            no_hist_info = any("Prediction history is empty" in m for m in info_msgs)
            # Only Model & Market CSV buttons should exist when history DB is empty!
            # Check dataframe count: Yield/Price/Hist tabs show 0 dataframes when empty; Model(3) + Market(1) = 4
            ok7a = no_yield_info and no_price_info and no_hist_info and (len(at_empty.dataframe) == 4)
            record(
                "7a. Empty database renders clean empty states and omits fake yield/price/history CSVs",
                ok7a,
                f"empty_msgs=({no_yield_info},{no_price_info},{no_hist_info}), dfs={len(at_empty.dataframe)}",
            )
        except Exception:
            record("7a. Empty DB handling", False, traceback.format_exc())

        # ── TESTS 1-6: Populated Yield, Price, History, Model, Market Reports & CSV Integrity ─
        try:
            hs.insert_prediction(
                prediction_type="Yield",
                crop="Rice",
                state="Telangana",
                district="Warangal",
                market=None,
                prediction_date="2026-11-25",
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

            at_pop = AppTest.from_function(run_reports, default_timeout=30)
            at_pop.session_state["_history_db_path"] = db_path
            at_pop.run()
            assert not at_pop.exception, f"Populated reports exception: {at_pop.exception}"

            dfs = [d.value for d in at_pop.dataframe]
            # Expected dfs order across tabs:
            # 0: Yield report df, 1: Price report df, 2: History report df,
            # 3: Model Yield df, 4: Model Price Full df, 5: Model Price Common df, 6: Market Summary df
            df_y_ui = dfs[0]
            df_p_ui = dfs[1]
            df_h_ui = dfs[2]
            df_my_ui = dfs[3]
            df_mp_full_ui = dfs[4]
            df_mp_common_ui = dfs[5]
            df_mkt_ui = dfs[6]

            # 1. Yield report
            ok1 = (
                len(df_y_ui) == 1
                and df_y_ui["Crop"].iloc[0] == "Rice"
                and "Predicted Yield (MT/ha)" in df_y_ui.columns
                and "Estimated Production (MT)" in df_y_ui.columns
            )
            csv_y_str = rpage._generate_yield_report_csv(df_y_ui)
            ok1_csv = ("FARMSATHI PRO - CROP YIELD PREDICTION REPORT" in csv_y_str) and ("Rice" in csv_y_str) and ("MT/ha" in csv_y_str)
            record("1. Crop Yield report generation & CSV export", ok1 and ok1_csv, f"rows={len(df_y_ui)}, csv_len={len(csv_y_str)}")

            # 2. Price report
            ok2 = (
                len(df_p_ui) == 1
                and df_p_ui["Market / APMC"].iloc[0] == "Lasalgaon"
                and "Predicted Modal Price (₹/quintal)" in df_p_ui.columns
            )
            csv_p_str = rpage._generate_price_report_csv(df_p_ui)
            ok2_csv = ("FARMSATHI PRO - CROP PRICE PREDICTION REPORT" in csv_p_str) and ("Lasalgaon" in csv_p_str) and ("1667.67" in csv_p_str)
            record("2. Crop Price report generation & CSV export", ok2 and ok2_csv, f"rows={len(df_p_ui)}, csv_len={len(csv_p_str)}")

            # 3. Prediction history export + filtering in UI
            at_pop.selectbox(key="rep_hist_type").select("Price").run()
            df_h_filtered = at_pop.dataframe[2].value
            ok3_filter = len(df_h_filtered) == 1 and df_h_filtered["Crop"].iloc[0] == "Onion"
            csv_h_df = pd.read_csv(io.StringIO(df_h_ui.to_csv(index=False)))
            ok3_csv = len(csv_h_df) == 2 and set(csv_h_df["Prediction Type"]) == {"Yield", "Price"}
            record("3. Prediction History filtered display & CSV export", ok3_filter and ok3_csv, f"all={len(csv_h_df)}, filtered_price={len(df_h_filtered)}")

            # 4. Model performance report
            eval_data = ds.get_model_evaluation_metrics()
            audit_json = rpage._load_optional_json(rpage.DEFAULT_AUDIT_JSON)
            yb = rpage._load_optional_json(rpage.DEFAULT_YIELD_BASELINE_JSON)
            pb = rpage._load_optional_json(rpage.DEFAULT_PRICE_BASELINE_JSON)
            csv_m_str = rpage._generate_model_performance_csv(eval_data, audit_json, yb, pb)
            ok4 = (
                len(df_my_ui) == 6
                and len(df_mp_full_ui) == 6
                and len(df_mp_common_ui) == 7
                and "Train=55216" in csv_m_str
                and "Full Test=102968" in csv_m_str
                and "FAIR COMMON SUBSET (92028 records" in csv_m_str
                and "XGBoost Regressor" in csv_m_str
                and "LightGBM Regressor" in csv_m_str
            )
            record("4. Model Performance report (6+6 algos, sample counts, subset separation, CSV)", ok4, f"csv_len={len(csv_m_str)}")

            # 5 & 6. Agricultural market summary & CSV file contents/integrity
            p_stats = ds.get_mandi_price_summaries()
            csv_mkt_str = rpage._generate_market_summary_csv(p_stats)
            rows_parsed = list(csv.reader(io.StringIO(csv_mkt_str)))
            ok56 = (
                len(df_mkt_ui) == 9
                and p_stats["total_records"] == 3157735
                and "Historical Agmarknet wholesale records only" in csv_mkt_str
                and len(rows_parsed) > 20
            )
            record("5-6. Agricultural Market Summary & CSV content integrity verified", ok56, f"commodities=9, csv_rows={len(rows_parsed)}")
        except Exception:
            record("1-6. Reports generation & downloads", False, traceback.format_exc())

        # ── TEST 7B: Missing / Corrupted Source File Handling ─────
        try:
            bad_db = os.path.join(tmpdir, "corrupt_rep.db")
            with open(bad_db, "w", encoding="utf-8") as f:
                f.write("NOT SQLITE")
            at_err = AppTest.from_function(run_reports, default_timeout=30)
            at_err.session_state["_history_db_path"] = bad_db
            at_err.session_state["_yield_metrics_path"] = os.path.join(tmpdir, "missing_ym.json")
            at_err.session_state["_price_parquet_path"] = os.path.join(tmpdir, "missing_p.parquet")
            at_err.run()
            assert not at_err.exception, f"Unhandled error on missing/corrupt sources: {at_err.exception}"
            errs = [e.value for e in at_err.error]
            db_err_ok = any("Database Error" in e for e in errs)
            model_err_ok = any("Model Evaluation Error" in e for e in errs)
            mkt_err_ok = any("Mandi Price Dataset Error" in e for e in errs)
            record("7b. Missing dataset, missing metrics, & corrupt DB handled safely", db_err_ok and model_err_ok and mkt_err_ok,
                   f"db={db_err_ok}, model={model_err_ok}, market={mkt_err_ok}")
        except Exception:
            record("7b. Missing/corrupt source handling", False, traceback.format_exc())

    # ── TEST 8: Full Application Navigation ───────────────────────
    try:
        app_path = os.path.abspath("app.py")
        at_app = AppTest.from_file(app_path, default_timeout=30).run()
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
        record("8. Full application navigation across all 8 sidebar routes", nav_ok, f"routes_verified={len(nav_keys)}")
    except Exception:
        record("8. Full app navigation", False, traceback.format_exc())

    passed = sum(1 for r in results if r[1] == "PASS")
    failed = sum(1 for r in results if r[1] == "FAIL")
    print("\n" + "=" * 80)
    print(f"PHASE 4 STEP 4.3D TEST SUMMARY: {passed}/{len(results)} PASSED, {failed} FAILED")
    print("=" * 80)


if __name__ == "__main__":
    run_tests()
