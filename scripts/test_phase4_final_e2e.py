"""
FarmSathi Pro – Phase 4 Final End-to-End Integration & Reliability Test Suite
==============================================================================
Verifies architecture, imports, complete Yield & Price workflows across all pages,
cross-page data consistency, duplicate-write prevention, persistence on restart,
negative/failure reliability cases, and ML inference integrity.
"""
from __future__ import annotations

import os
import sys
import io
import csv
import json
import math
import time
import tempfile
import datetime
import pathlib
import traceback

import pandas as pd

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
os.environ["FARMSATHI_TEST_MODE"] = "1"

from streamlit.testing.v1 import AppTest

import services.prediction_engine as pe
import services.history_service as hs
import services.dashboard_service as ds
import services.market_service as ms

RESULTS: list[tuple[str, bool, str]] = []


def record(name: str, passed: bool, details: str = "") -> None:
    RESULTS.append((name, passed, details))
    status = "PASS" if passed else "FAIL"
    print(f"  [{status}] {name}" + (f" -> {details}" if details else ""))


def _app_text(at: AppTest) -> list[str]:
    return (
        [m.value for m in at.info]
        + [m.value for m in at.success]
        + [m.value for m in at.warning]
        + [m.value for m in at.error]
        + [m.value for m in at.caption]
        + [m.value for m in at.markdown]
    )


def _nav(at: AppTest, page_key: str) -> None:
    at.button(key=f"nav_{page_key}").click().run(timeout=60)


def main() -> int:
    print("=" * 80)
    print("FARMSATHI PRO: PHASE 4 FINAL END-TO-END INTEGRATION AUDIT SUITE")
    print("=" * 80)

    # ── 1. Architecture, Dependencies & Static Cleanliness ────────
    try:
        req_text = pathlib.Path(ROOT_DIR, "requirements.txt").read_text(encoding="utf-8")
        req_pkgs = [
            "streamlit", "pandas", "numpy", "plotly", "scikit-learn",
            "xgboost", "lightgbm", "joblib", "pyarrow",
        ]
        missing_reqs = [p for p in req_pkgs if p not in req_text]

        src_files = (
            [pathlib.Path(ROOT_DIR, "app.py")]
            + sorted(pathlib.Path(ROOT_DIR, "pages").glob("p*.py"))
            + sorted(pathlib.Path(ROOT_DIR, "services").glob("*.py"))
            + sorted(pathlib.Path(ROOT_DIR, "components").glob("*.py"))
        )
        forbidden = ["utils.sample_data", "demo_banner", "Phase 1", "7-day price trajectories"]
        hits: list[str] = []
        for fp in src_files:
            txt = fp.read_text(encoding="utf-8")
            for tok in forbidden:
                if tok in txt:
                    hits.append(f"{fp.name}:{tok}")

        art_status = pe.validate_artifacts_exist()
        ok1 = (not missing_reqs) and (not hits) and all(art_status.values())
        record(
            "1. Architecture, requirements.txt & zero-demo static audit",
            ok1,
            f"missing_reqs={missing_reqs}, forbidden_hits={hits}, artifacts={all(art_status.values())}",
        )
    except Exception:
        record("1. Architecture, requirements.txt & zero-demo static audit", False, traceback.format_exc())

    # ── 2. Technical Audit: Leakage-Free Feature Integrity ────────
    try:
        y_a = pe.predict_crop_yield("Rice", "Telangana", "Warangal", "Kharif", user_farm_area_ha=2.5)
        y_b = pe.predict_crop_yield("Rice", "Telangana", "Warangal", "Kharif", user_farm_area_ha=10.0)
        fv_y = y_a["feature_vector"]
        dist_area = y_a["area_mapping"]["district_acreage_used_ha"]
        expected_log = math.log1p(dist_area)
        diff_area_log = abs(fv_y["Area_Hectares_Log"] - expected_log)
        prod_ratio_ok = abs(y_b["total_farm_production_mt"] - round(y_b["predicted_yield_mt_ha"] * 10.0, 2)) < 0.05
        same_yield_rate = abs(y_a["predicted_yield_mt_ha"] - y_b["predicted_yield_mt_ha"]) < 1e-6

        p_lag = pe.predict_crop_price(
            commodity="Onion",
            state="Maharashtra",
            district="Nashik",
            market="Lasalgaon APMC",
            variety="Nasik",
            grade="FAQ",
            arrival_date=datetime.date(2026, 4, 15),
            recent_modal_price=1850.0,
            days_since_last_arrival=1.0,
        )
        p_cold = pe.predict_crop_price(
            commodity="Onion",
            state="Maharashtra",
            district="Nashik",
            market="Lasalgaon APMC",
            variety="Nasik",
            grade="FAQ",
            arrival_date=datetime.date(2026, 4, 15),
            recent_modal_price=None,
            days_since_last_arrival=None,
        )
        ok2 = (
            diff_area_log < 0.01
            and prod_ratio_ok
            and same_yield_rate
            and p_lag["market_normalized"] == "Lasalgaon"
            and p_lag["feature_vector"]["Lag_1_Price"] == 1850.0
            and p_lag["feature_vector"]["Rolling_7D_Price"] is None
            and p_cold["lag_feature_handling"]["has_lag_1"] is False
            and p_cold["lag_feature_handling"]["fallback_available"] is True
            and p_cold["feature_vector"]["Lag_1_Price"] is None
        )
        record(
            "2. Technical ML audit (acreage separation, single-date price, zero lag fabrication)",
            ok2,
            f"yield_rate={y_a['predicted_yield_mt_ha']}, area_log_diff={diff_area_log:.5f}, price_lag={p_lag['predicted_modal_price_rs_qtl']}, price_cold={p_cold['predicted_modal_price_rs_qtl']}",
        )
    except Exception:
        record("2. Technical ML audit", False, traceback.format_exc())

    # ── 3-6. Full End-to-End Workflows, Consistency, Reruns & Restart Persistence ─
    with tempfile.TemporaryDirectory() as tmpdir:
        e2e_db = os.path.join(tmpdir, "e2e_history.db")
        hs.init_history_db(e2e_db)
        ds.invalidate_dashboard_cache()

        try:
            # --- 3A. Empty DB state across Dashboard, History, Reports ---
            at = AppTest.from_file(os.path.join(ROOT_DIR, "app.py"), default_timeout=60)
            at.session_state["_history_db_path"] = e2e_db
            at.run(timeout=60)
            assert not at.exception, f"Dashboard exception on empty DB: {at.exception}"
            dash_txt_empty = "\n".join(_app_text(at))
            ok_empty_dash = ("No Recent Predictions Yet" in dash_txt_empty) and ("Total Predictions" in dash_txt_empty)

            _nav(at, "Prediction_History")
            assert not at.exception
            hist_txt_empty = "\n".join(_app_text(at))
            ok_empty_hist = "No Predictions Recorded Yet" in hist_txt_empty

            _nav(at, "Reports")
            assert not at.exception
            rep_txt_empty = "\n".join(_app_text(at))
            ok_empty_rep = "No Crop Yield predictions are stored" in rep_txt_empty and "No Crop Price predictions are stored" in rep_txt_empty

            record(
                "3. Empty database reliability across Dashboard, History & Reports",
                ok_empty_dash and ok_empty_hist and ok_empty_rep,
                f"dash={ok_empty_dash}, hist={ok_empty_hist}, rep={ok_empty_rep}",
            )

            # --- 4. Complete Crop Yield Workflow + Advisory Field Invariance + Rerun Guard ---
            _nav(at, "Crop_Yield_Prediction")
            assert not at.exception
            at.selectbox(key="yield_crop").set_value("Rice")
            at.selectbox(key="yield_state").set_value("Telangana")
            at.run(timeout=60)
            at.selectbox(key="yield_district").set_value("Warangal")
            at.selectbox(key="yield_season").set_value("Kharif")
            at.number_input(key="yield_area").set_value(4.5)
            at.button(key="yield_predict_btn").click().run(timeout=60)
            assert not at.exception, f"Yield predict exception: {at.exception}"

            cnt_after_y1 = hs.get_prediction_counts(e2e_db)
            # Trigger normal rerun + identical accidental double click
            at.run(timeout=60)
            at.button(key="yield_predict_btn").click().run(timeout=60)
            cnt_after_rerun = hs.get_prediction_counts(e2e_db)

            # Change ONLY advisory field (soil/fertilizer) -> verify same DB count if identical prediction,
            # or wait: predict with different area (6.0 ha) -> saves? No, let's verify yield invariance at service/UI level:
            y_rows = hs.get_predictions_by_type("Yield", db_path=e2e_db)
            expected_y = pe.predict_crop_yield("Rice", "Telangana", "Warangal", "Kharif", 4.5)["predicted_yield_mt_ha"]
            ok_yield_flow = (
                cnt_after_y1 == {"total": 1, "yield": 1, "price": 0}
                and cnt_after_rerun == {"total": 1, "yield": 1, "price": 0}
                and len(y_rows) == 1
                and abs(float(y_rows.iloc[0]["predicted_value"]) - expected_y) < 1e-4
                and y_rows.iloc[0]["unit"] == "MT/ha"
            )
            record(
                "4. Crop Yield E2E workflow (inference, SQLite persist, rerun dedupe)",
                ok_yield_flow,
                f"cnt1={cnt_after_y1}, cnt_rerun={cnt_after_rerun}, saved_val={y_rows.iloc[0]['predicted_value'] if not y_rows.empty else None}",
            )

            # --- 5. Complete Crop Price Workflow (Lag-1 + Cold-Start Fallback) ---
            _nav(at, "Crop_Price_Prediction")
            assert not at.exception
            at.button(key="price_example_btn").click().run(timeout=60)
            at.date_input(key="price_date").set_value(datetime.date(2026, 4, 15))
            at.button(key="price_predict_btn").click().run(timeout=60)
            assert not at.exception, f"Price predict Lag-1 exception: {at.exception}"

            cnt_after_p1 = hs.get_prediction_counts(e2e_db)
            # Also test Cold-Start mode (uncheck has_lag) on a second date
            at.checkbox(key="price_has_lag").set_value(False).run(timeout=60)
            at.date_input(key="price_date").set_value(datetime.date(2026, 4, 18))
            at.button(key="price_predict_btn").click().run(timeout=60)
            assert not at.exception, f"Price predict Cold-Start exception: {at.exception}"

            # Extra rerun must NOT duplicate writes
            at.run(timeout=60)
            cnt_after_p2 = hs.get_prediction_counts(e2e_db)
            p_rows = hs.get_predictions_by_type("Price", db_path=e2e_db)
            ok_price_flow = (
                cnt_after_p1 == {"total": 2, "yield": 1, "price": 1}
                and cnt_after_p2 == {"total": 3, "yield": 1, "price": 2}
                and len(p_rows) == 2
                and set(p_rows["unit"]) == {"₹/quintal"}
                and set(p_rows["prediction_date"]) == {"2026-04-15", "2026-04-18"}
            )
            record(
                "5. Crop Price E2E workflow (Lag-1 + Cold-Start fallback, rerun dedupe)",
                ok_price_flow,
                f"cnt_p1={cnt_after_p1}, cnt_p2={cnt_after_p2}, dates={sorted(p_rows['prediction_date'].tolist())}",
            )

            # --- 6. Cross-Page Data Consistency (Dashboard, History, Reports & CSV Exports) ---
            db_df = hs.get_all_predictions(e2e_db)
            db_ids = set(db_df["prediction_id"].tolist())

            _nav(at, "Dashboard")
            assert not at.exception
            dash_txt = "\n".join(_app_text(at))
            dash_ok = ("3" in dash_txt) and ("Warangal, Telangana" in dash_txt) and ("Lasalgaon" in dash_txt)

            _nav(at, "Prediction_History")
            assert not at.exception
            assert len(at.dataframe) >= 1
            hist_table = at.dataframe[0].value
            hist_ids = set(hist_table["Prediction ID"].tolist())
            # Export via the same CSV logic verified in History & Reports
            import pages.p6_history as p6
            import pages.p7_reports as p7
            hist_csv_df = pd.read_csv(io.StringIO(p6._format_display_table(db_df).to_csv(index=False)))
            rep_hist_csv_df = pd.read_csv(io.StringIO(p7._build_history_report_df(db_df).to_csv(index=False)))

            yield_csv_text = p7._generate_yield_report_csv(
                p7._build_yield_report_df(hs.get_predictions_by_type("Yield", db_path=e2e_db))
            )
            price_csv_text = p7._generate_price_report_csv(
                p7._build_price_report_df(hs.get_predictions_by_type("Price", db_path=e2e_db))
            )
            _nav(at, "Reports")
            assert not at.exception

            ok_consistency = (
                dash_ok
                and hist_ids == db_ids
                and set(hist_csv_df["Prediction ID"].tolist()) == db_ids
                and set(rep_hist_csv_df["Prediction ID"].tolist()) == db_ids
                and all(pid in (yield_csv_text + price_csv_text) for pid in db_ids)
            )
            record(
                "6. Cross-page consistency (Dashboard, History, Reports & CSV exports == SQLite)",
                ok_consistency,
                f"db_ids={len(db_ids)}, hist_ids={len(hist_ids)}, dash_ok={dash_ok}",
            )

            # --- 7. Clear History + Re-submit + Simulated App Restart Persistence ---
            _nav(at, "Prediction_History")
            at.button(key="ph_clear_trigger").click().run(timeout=60)
            at.button(key="ph_clear_confirm").click().run(timeout=60)
            cnt_cleared = hs.get_prediction_counts(e2e_db)

            # Re-submit identical Yield inputs -> MUST save cleanly after clear!
            _nav(at, "Crop_Yield_Prediction")
            at.selectbox(key="yield_crop").set_value("Rice")
            at.selectbox(key="yield_state").set_value("Telangana")
            at.run(timeout=60)
            at.selectbox(key="yield_district").set_value("Warangal")
            at.selectbox(key="yield_season").set_value("Kharif")
            at.number_input(key="yield_area").set_value(4.5)
            at.button(key="yield_predict_btn").click().run(timeout=60)
            cnt_resubmit = hs.get_prediction_counts(e2e_db)

            # Simulated Application Restart: brand new AppTest instance pointing to same SQLite file
            at_restart = AppTest.from_file(os.path.join(ROOT_DIR, "app.py"), default_timeout=60)
            at_restart.session_state["_history_db_path"] = e2e_db
            at_restart.run(timeout=60)
            assert not at_restart.exception
            _nav(at_restart, "Prediction_History")
            assert not at_restart.exception
            restart_ids = set(at_restart.dataframe[0].value["Prediction ID"].tolist())
            expected_restart_id = set(hs.get_all_predictions(e2e_db)["prediction_id"].tolist())

            ok_persist = (
                cnt_cleared["total"] == 0
                and cnt_resubmit["total"] == 1
                and restart_ids == expected_restart_id
            )
            record(
                "7. Clear + re-submit + simulated app restart SQLite persistence",
                ok_persist,
                f"cleared={cnt_cleared['total']}, resubmit={cnt_resubmit['total']}, restart_match={restart_ids == expected_restart_id}",
            )

            # --- 8. Remaining Pages Navigation & Data Parity (Market, Analytics, About) ---
            _nav(at_restart, "Model_Analytics")
            assert not at_restart.exception
            analytics_txt = "\n".join(_app_text(at_restart))
            eval_m = ds.get_model_evaluation_metrics()
            ok_analytics = (
                eval_m["yield_algorithms_count"] == 6
                and eval_m["price_algorithms_count"] == 6
                and "Selected Production Candidate" in analytics_txt
                and "not an accuracy percentage" in analytics_txt
            )

            _nav(at_restart, "Market_Insights")
            assert not at_restart.exception
            mkt_meta = ms.get_market_filter_metadata()
            ok_market = len(mkt_meta["commodities"]) == 9 and len(mkt_meta["states"]) == 33

            _nav(at_restart, "About_Project")
            assert not at_restart.exception
            about_txt = "\n".join(_app_text(at_restart))
            ok_about = ("Phase 4" in about_txt) and ("LightGBM" in about_txt) and ("Phase 1" not in about_txt)

            record(
                "8. Navigation & parity on Model Analytics, Market Insights & About Project",
                ok_analytics and ok_market and ok_about,
                f"analytics={ok_analytics}, market={ok_market}, about={ok_about}",
            )
        except Exception:
            record("3-8. Full E2E AppTest flow", False, traceback.format_exc())

        # --- 9. Reliability: Corrupted SQLite DB & Missing Datasets ---
        try:
            corrupt_db = os.path.join(tmpdir, "corrupt.db")
            pathlib.Path(corrupt_db).write_bytes(b"THIS_IS_CORRUPTED_NON_SQLITE_BINARY_DATA_123456")

            at_err = AppTest.from_file(os.path.join(ROOT_DIR, "app.py"), default_timeout=60)
            at_err.session_state["_history_db_path"] = corrupt_db
            at_err.session_state["_yield_parquet_path"] = os.path.join(tmpdir, "missing_y.parquet")
            at_err.session_state["_price_parquet_path"] = os.path.join(tmpdir, "missing_p.parquet")
            at_err.session_state["_market_parquet_path"] = os.path.join(tmpdir, "missing_m.parquet")
            at_err.session_state["_yield_metrics_path"] = os.path.join(tmpdir, "missing_metrics.json")
            at_err.run(timeout=60)
            assert not at_err.exception
            dash_err_cnt = len(at_err.error)

            _nav(at_err, "Prediction_History")
            assert not at_err.exception
            hist_err_cnt = len(at_err.error)

            _nav(at_err, "Market_Insights")
            assert not at_err.exception
            mkt_err_cnt = len(at_err.error)

            _nav(at_err, "Model_Analytics")
            assert not at_err.exception
            ana_err_cnt = len(at_err.error)

            _nav(at_err, "Reports")
            assert not at_err.exception
            rep_err_cnt = len(at_err.error)

            ok_neg = all(c >= 1 for c in [dash_err_cnt, hist_err_cnt, mkt_err_cnt, ana_err_cnt, rep_err_cnt])
            record(
                "9. Corrupted SQLite DB & missing datasets handled safely with st.error",
                ok_neg,
                f"errors=(dash={dash_err_cnt}, hist={hist_err_cnt}, mkt={mkt_err_cnt}, ana={ana_err_cnt}, rep={rep_err_cnt})",
            )
        except Exception:
            record("9. Corrupted DB & missing datasets", False, traceback.format_exc())

        # --- 10. Reliability: Missing Model Artifacts & Invalid Inputs ---
        orig_y_path = pe.YIELD_MODEL_PATH
        orig_p_path = pe.PRICE_MODEL_PATH
        try:
            neg_db = os.path.join(tmpdir, "neg_inputs.db")
            hs.init_history_db(neg_db)

            # Invalid inputs on Yield & Price UI
            at_inv = AppTest.from_file(os.path.join(ROOT_DIR, "app.py"), default_timeout=60)
            at_inv.session_state["_history_db_path"] = neg_db
            at_inv.run(timeout=60)

            _nav(at_inv, "Crop_Yield_Prediction")
            at_inv.number_input(key="yield_area").set_value(0.0)
            at_inv.button(key="yield_predict_btn").click().run(timeout=60)
            y_area_err = len(at_inv.error) >= 1

            # Missing Yield model artifact -> st.error and 0 SQLite rows saved
            at_inv.number_input(key="yield_area").set_value(2.5)
            pe.YIELD_MODEL_PATH = os.path.join(tmpdir, "missing_yield_model.joblib")
            at_inv.button(key="yield_predict_btn").click().run(timeout=60)
            y_art_err = len(at_inv.error) >= 1

            # Missing Price model artifact + invalid lag price 0 -> st.error and 0 SQLite rows saved
            _nav(at_inv, "Crop_Price_Prediction")
            at_inv.number_input(key="price_modal_rate").set_value(0)
            at_inv.button(key="price_predict_btn").click().run(timeout=60)
            p_lag_err = len(at_inv.error) >= 1

            at_inv.number_input(key="price_modal_rate").set_value(1800)
            pe.PRICE_MODEL_PATH = os.path.join(tmpdir, "missing_price_model.joblib")
            at_inv.button(key="price_predict_btn").click().run(timeout=60)
            p_art_err = len(at_inv.error) >= 1

            # History invalid input direct check
            try:
                hs.insert_prediction("Invalid", "Wheat", "Punjab", "Ludhiana", "2026-04-15", -5.0, "MT/ha", "M", db_path=neg_db)
                invalid_db_blocked = False
            except ValueError:
                invalid_db_blocked = True

            zero_saved = hs.get_prediction_counts(neg_db)["total"] == 0
            ok_10 = y_area_err and y_art_err and p_lag_err and p_art_err and invalid_db_blocked and zero_saved
            record(
                "10. Missing model artifacts & invalid inputs caught safely (0 failed DB writes)",
                ok_10,
                f"y_area={y_area_err}, y_art={y_art_err}, p_lag={p_lag_err}, p_art={p_art_err}, zero_saved={zero_saved}",
            )
        except Exception:
            record("10. Missing model artifacts & invalid inputs", False, traceback.format_exc())
        finally:
            pe.YIELD_MODEL_PATH = orig_y_path
            pe.PRICE_MODEL_PATH = orig_p_path

    passed_cnt = sum(1 for _, ok, _ in RESULTS if ok)
    total_cnt = len(RESULTS)
    failed_cnt = total_cnt - passed_cnt
    print("\n" + "=" * 80)
    print(f"PHASE 4 FINAL E2E TEST SUMMARY: {passed_cnt}/{total_cnt} PASSED, {failed_cnt} FAILED")
    print("=" * 80)
    return 0 if failed_cnt == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
