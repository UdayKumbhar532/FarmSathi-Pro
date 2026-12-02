import os
import sys
import json
import sqlite3
import subprocess
import tempfile
import traceback

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd
from streamlit.testing.v1 import AppTest

from services import history_service as hs
from services import dashboard_service as ds


def run_tests():
    print("=" * 80)
    print("FARMSATHI PRO: PHASE 4 STEP 4.2 — HISTORY & DASHBOARD SERVICES TESTS")
    print("=" * 80)

    results = []

    def record(name, ok, detail=""):
        status = "PASS" if ok else "FAIL"
        results.append((name, status, detail))
        print(f"  [{status}] {name} -> {detail}")

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "nested", "test_history.db")

        # ── TEST 1: Database Creation ─────────────────────────────
        try:
            created_path = hs.init_history_db(db_path=db_path)
            exists = os.path.exists(created_path)
            conn = sqlite3.connect(created_path)
            try:
                tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
            finally:
                conn.close()
            ok1 = exists and ("predictions" in tables)
            record("1. Database creation (auto-dir, table & indexes)", ok1, f"path={created_path}, tables={tables}")
        except Exception:
            record("1. Database creation", False, traceback.format_exc())

        # ── TEST 2: Successful Yield Prediction Insertion & Validation ─
        try:
            res_y = hs.insert_prediction(
                prediction_type="Yield",
                crop="Rice",
                state="Telangana",
                district="Warangal",
                market=None,
                prediction_date="2026-12-01",
                predicted_value=3.0966,
                unit="MT/ha",
                model_name="XGBoost Regressor (hist binning, depth=8)",
                db_path=db_path,
            )
            # Ensure failed/invalid yield prediction is rejected and NOT stored
            rejected = False
            try:
                hs.insert_prediction(
                    prediction_type="Yield",
                    crop="Rice",
                    state="Telangana",
                    district="Warangal",
                    prediction_date="2026-12-01",
                    predicted_value=-1.5,
                    unit="MT/ha",
                    model_name="XGBoost",
                    db_path=db_path,
                )
            except ValueError:
                rejected = True

            ok2 = res_y["inserted"] is True and res_y["prediction_id"].startswith("YLD-") and rejected
            record("2. Successful Yield insertion & invalid rejection", ok2, f"id={res_y['prediction_id']}, invalid_rejected={rejected}")
        except Exception:
            record("2. Yield insertion", False, traceback.format_exc())

        # ── TEST 3: Successful Price Prediction Insertion & Validation ─
        try:
            res_p = hs.insert_prediction(
                prediction_type="Price",
                crop="Onion",
                state="Maharashtra",
                district="Nashik",
                market="Lasalgaon",
                prediction_date="2026-12-05",
                predicted_value=1667.67,
                unit="₹/quintal",
                model_name="LightGBM Regressor (native NaN handling, lr=0.08)",
                db_path=db_path,
            )
            # Missing market must fail for Price
            price_rejected = False
            try:
                hs.insert_prediction(
                    prediction_type="Price",
                    crop="Onion",
                    state="Maharashtra",
                    district="Nashik",
                    market=None,
                    prediction_date="2026-12-05",
                    predicted_value=1667.67,
                    unit="₹/quintal",
                    model_name="LightGBM",
                    db_path=db_path,
                )
            except ValueError:
                price_rejected = True

            ok3 = res_p["inserted"] is True and res_p["prediction_id"].startswith("PRC-") and price_rejected
            record("3. Successful Price insertion & missing-market rejection", ok3, f"id={res_p['prediction_id']}, missing_mkt_rejected={price_rejected}")
        except Exception:
            record("3. Price insertion", False, traceback.format_exc())

        # ── TEST 4: Retrieval and Filtering ───────────────────────
        try:
            df_all = hs.get_all_predictions(db_path=db_path)
            df_y = hs.get_predictions_by_type("Yield", db_path=db_path)
            df_p = hs.get_predictions_by_type("Price", db_path=db_path)
            ok4 = (len(df_all) == 2 and len(df_y) == 1 and len(df_p) == 1 and df_y.iloc[0]["crop"] == "Rice" and df_p.iloc[0]["market"] == "Lasalgaon")
            record("4. Retrieval and type filtering", ok4, f"all={len(df_all)}, yield={len(df_y)}, price={len(df_p)}")
        except Exception:
            record("4. Retrieval & filtering", False, traceback.format_exc())

        # ── TEST 5: Recent Activity Retrieval ─────────────────────
        try:
            # Insert a 3rd prediction with distinct crop
            hs.insert_prediction(
                prediction_type="Yield",
                crop="Wheat",
                state="Punjab",
                district="Ludhiana",
                prediction_date="2026-12-01",
                predicted_value=4.65,
                unit="MT/ha",
                model_name="XGBoost Regressor",
                db_path=db_path,
            )
            recent_2 = hs.get_recent_predictions(limit=2, db_path=db_path)
            ok5 = (len(recent_2) == 2 and recent_2.iloc[0]["crop"] == "Wheat" and recent_2.iloc[1]["crop"] == "Onion")
            record("5. Recent activity retrieval (newest-first ordering)", ok5, f"top2={recent_2['crop'].tolist()}")
        except Exception:
            record("5. Recent activity retrieval", False, traceback.format_exc())

        # ── TEST 6: Persistence After Application Restart ─────────
        try:
            # Run a separate Python subprocess to simulate app restart & cold read
            code = (
                "import sys; sys.path.insert(0, '.'); "
                "from services.history_service import get_prediction_counts, get_all_predictions; "
                f"c = get_prediction_counts(db_path={db_path!r}); "
                f"df = get_all_predictions(db_path={db_path!r}); "
                "print(c['total'], c['yield'], c['price'], len(df))"
            )
            proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
            parts = proc.stdout.strip().split()
            ok6 = (parts == ["3", "2", "1", "3"])
            record("6. Persistence after simulated application restart (subprocess)", ok6, f"stdout={proc.stdout.strip()}")
        except Exception:
            record("6. Persistence after restart", False, traceback.format_exc())

        # ── TEST 7: Duplicate Prevention (DB + Streamlit Reruns) ──
        try:
            # 7a. Direct idempotent event_key & rapid callback deduplication
            d1 = hs.insert_prediction(
                prediction_type="Price",
                crop="Maize",
                state="Karnataka",
                district="Haveri",
                market="Haveri",
                prediction_date="2026-12-01",
                predicted_value=2100.0,
                unit="₹/quintal",
                model_name="LightGBM Regressor",
                event_key="evt-123",
                db_path=db_path,
            )
            d2 = hs.insert_prediction(
                prediction_type="Price",
                crop="Maize",
                state="Karnataka",
                district="Haveri",
                market="Haveri",
                prediction_date="2026-12-01",
                predicted_value=2100.0,
                unit="₹/quintal",
                model_name="LightGBM Regressor",
                event_key="evt-123",
                db_path=db_path,
            )
            # Rapid duplicate callback without event_key (within 3s dedupe window)
            d3 = hs.insert_prediction(
                prediction_type="Price",
                crop="Maize",
                state="Karnataka",
                district="Haveri",
                market="Haveri",
                prediction_date="2026-12-01",
                predicted_value=2100.0,
                unit="₹/quintal",
                model_name="LightGBM Regressor",
                db_path=db_path,
            )

            # 7b. Live Streamlit AppTest rerun test on Yield and Price pages
            ui_db_path = os.path.join(tmpdir, "ui_history.db")
            hs.init_history_db(ui_db_path)

            def run_yield_ui():
                import pages.p2_yield as ypage
                ypage.render()

            at_y = AppTest.from_function(run_yield_ui, default_timeout=30)
            at_y.session_state["_history_db_path"] = ui_db_path
            at_y.run()
            # Trigger invalid prediction (area = 0) -> must NOT save!
            at_y.number_input(key="yield_area").set_value(0.0).run()
            at_y.button(key="yield_predict_btn").click().run()
            cnt_after_invalid = hs.get_prediction_counts(ui_db_path)["total"]

            # Trigger valid prediction
            at_y.button(key="yield_example_btn").click().run()
            at_y.button(key="yield_predict_btn").click().run()
            cnt_after_valid = hs.get_prediction_counts(ui_db_path)["yield"]

            # Trigger Streamlit reruns (changing advisory field + bare rerun) -> must stay 1!
            at_y.selectbox(key="yield_soil").select("Black (Regur)").run()
            at_y.run()
            cnt_after_reruns = hs.get_prediction_counts(ui_db_path)["yield"]

            # Also test Price page UI saving & rerun dedup
            def run_price_ui():
                import pages.p3_price as ppage
                ppage.render()

            at_p = AppTest.from_function(run_price_ui, default_timeout=30)
            at_p.session_state["_history_db_path"] = ui_db_path
            at_p.run()
            at_p.button(key="price_example_btn").click().run()
            at_p.button(key="price_predict_btn").click().run()
            cnt_price_1 = hs.get_prediction_counts(ui_db_path)["price"]
            at_p.checkbox(key="price_has_lag").uncheck().run() # widget rerun without predict click
            cnt_price_rerun = hs.get_prediction_counts(ui_db_path)["price"]

            ok7 = (
                d1["inserted"] is True
                and d2["inserted"] is False
                and d3["inserted"] is False
                and cnt_after_invalid == 0
                and cnt_after_valid == 1
                and cnt_after_reruns == 1
                and cnt_price_1 == 1
                and cnt_price_rerun == 1
            )
            record(
                "7. Duplicate prevention & failed-prediction exclusion in DB and Streamlit reruns",
                ok7,
                f"db_dup=({d1['inserted']},{d2['inserted']},{d3['inserted']}), invalid_cnt={cnt_after_invalid}, yield_cnt=({cnt_after_valid}->{cnt_after_reruns}), price_cnt=({cnt_price_1}->{cnt_price_rerun})",
            )
        except Exception:
            record("7. Duplicate prevention", False, traceback.format_exc())

        # ── TEST 8: Dashboard Aggregation Accuracy & Cache Refresh ─
        try:
            # Verify initial history summary on ui_db_path (1 Yield, 1 Price)
            sum_before = ds.get_prediction_activity_summary(db_path=ui_db_path)
            y_total_before = ds.get_total_yield_predictions(db_path=ui_db_path)
            p_total_before = ds.get_total_price_predictions(db_path=ui_db_path)
            recent_before = ds.get_recent_prediction_activities(limit=5, db_path=ui_db_path)

            # Insert a new Yield record -> confirm cache refreshes immediately!
            hs.insert_prediction(
                prediction_type="Yield",
                crop="Maize",
                state="Karnataka",
                district="Haveri",
                prediction_date="2026-12-01",
                predicted_value=3.45,
                unit="MT/ha",
                model_name="XGBoost Regressor",
                db_path=ui_db_path,
            )
            y_total_after = ds.get_total_yield_predictions(db_path=ui_db_path)
            recent_after = ds.get_recent_prediction_activities(limit=5, db_path=ui_db_path)

            # Supported crops, yield stats, mandi summaries, and ML metrics
            crops_cfg = ds.get_supported_crops()
            y_stats = ds.get_crop_yield_statistics()
            p_stats = ds.get_mandi_price_summaries()
            m_metrics = ds.get_model_evaluation_metrics()

            ok8 = (
                y_total_before == 1
                and p_total_before == 1
                and sum_before["total"] == 2
                and len(recent_before) == 2
                and y_total_after == 2
                and len(recent_after) == 3
                and recent_after.iloc[0]["crop"] == "Maize"
                and crops_cfg["yield_crops_count"] == 9
                and y_stats["positive_records"] == 65636
                and y_stats["crops_count"] == 9
                and p_stats["total_records"] == 3157735
                and p_stats["latest_year"] == 2026
                and m_metrics["yield_algorithms_count"] == 6
                and m_metrics["price_algorithms_count"] == 6
            )
            record(
                "8. Dashboard aggregation accuracy & immediate cache refresh on write",
                ok8,
                f"user_preds=({y_total_before}->{y_total_after} yield, {p_total_before} price), yield_rows={y_stats['positive_records']}, price_rows={p_stats['total_records']}, models=6+6",
            )
        except Exception:
            record("8. Dashboard aggregation accuracy", False, traceback.format_exc())

        # ── TEST 9: Missing or Corrupted Source File Handling ─────
        try:
            # Missing parquet
            err_missing_y = False
            try:
                ds.get_crop_yield_statistics(yield_parquet_path=os.path.join(tmpdir, "does_not_exist.parquet"))
            except ds.DashboardDataError:
                err_missing_y = True

            # Corrupted parquet
            bad_parquet = os.path.join(tmpdir, "corrupt.parquet")
            with open(bad_parquet, "w", encoding="utf-8") as f:
                f.write("NOT A VALID PARQUET FILE")
            err_corrupt_p = False
            try:
                ds.get_mandi_price_summaries(price_parquet_path=bad_parquet)
            except ds.DashboardDataError:
                err_corrupt_p = True

            # Corrupted JSON
            bad_json = os.path.join(tmpdir, "corrupt.json")
            with open(bad_json, "w", encoding="utf-8") as f:
                f.write("{invalid_json")
            err_corrupt_json = False
            try:
                ds.get_model_evaluation_metrics(yield_metrics_path=bad_json)
            except ds.DashboardDataError:
                err_corrupt_json = True

            # Corrupted SQLite file
            bad_db = os.path.join(tmpdir, "corrupt.db")
            with open(bad_db, "w", encoding="utf-8") as f:
                f.write("NOT A SQLITE DB")
            err_corrupt_db = False
            try:
                hs.get_all_predictions(db_path=bad_db)
            except hs.HistoryServiceError:
                err_corrupt_db = True

            ok9 = err_missing_y and err_corrupt_p and err_corrupt_json and err_corrupt_db
            record(
                "9. Missing or corrupted source file handling",
                ok9,
                f"missing_parquet={err_missing_y}, corrupt_parquet={err_corrupt_p}, corrupt_json={err_corrupt_json}, corrupt_db={err_corrupt_db}",
            )
        except Exception:
            record("9. Corrupted source handling", False, traceback.format_exc())

    passed = sum(1 for r in results if r[1] == "PASS")
    failed = sum(1 for r in results if r[1] == "FAIL")
    print("\n" + "=" * 80)
    print(f"PHASE 4 STEP 4.2 TEST SUMMARY: {passed}/{len(results)} PASSED, {failed} FAILED")
    print("=" * 80)


if __name__ == "__main__":
    run_tests()
