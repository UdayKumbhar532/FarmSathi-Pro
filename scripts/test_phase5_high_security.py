"""
FarmSathi Pro – Phase 5, Step 2: High-Severity Security Fixes Test Suite
=========================================================================
Verifies:
  1. SEC-HIGH-01: Malicious HTML/XSS payloads in custom UI inputs (Yield & Price)
     are escaped and rendered as inert text rather than executable markup.
  2. SEC-HIGH-01: Untrusted/malicious SQLite-stored records render safely escaped
     in Dashboard Recent Activity items.
  3. Regression: Normal agricultural text and UI layout/results remain intact.
  4. CFG-HIGH-01: .gitignore excludes sensitive, temporary, raw, and unused
     artifacts while preserving every model, config, and dataset required at runtime.
  5. Runtime artifacts availability: All required models, encoders, and datasets
     remain present and intact on disk.
"""
from __future__ import annotations

import os
import sys
import html
import subprocess
import tempfile
import datetime
import traceback

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
os.environ["FARMSATHI_TEST_MODE"] = "1"

from streamlit.testing.v1 import AppTest

import services.prediction_engine as pe
import services.history_service as hs
import services.dashboard_service as ds

RESULTS: list[tuple[str, bool, str]] = []


def record(name: str, passed: bool, details: str = "") -> None:
    RESULTS.append((name, passed, details))
    status = "PASS" if passed else "FAIL"
    print(f"  [{status}] {name}" + (f" -> {details}" if details else ""))


def _all_markdown(at: AppTest) -> str:
    return "\n".join(m.value for m in at.markdown)


def _git_check_ignored(rel_path: str) -> bool:
    """Return True if git check-ignore --no-index matches the path against .gitignore."""
    res = subprocess.run(
        ["git", "check-ignore", "--no-index", "-q", rel_path],
        cwd=ROOT_DIR,
        capture_output=True,
        text=True,
    )
    return res.returncode == 0


def main() -> int:
    print("=" * 80)
    print("FARMSATHI PRO: PHASE 5 STEP 2 — HIGH-SEVERITY SECURITY FIX TESTS")
    print("=" * 80)

    with tempfile.TemporaryDirectory() as tmpdir:
        test_db = os.path.join(tmpdir, "sec_test.db")
        hs.init_history_db(test_db)
        ds.invalidate_dashboard_cache()

        # ── TEST 1: SEC-HIGH-01 Yield Custom Input HTML Injection Escaping ────
        try:
            xss_state = '<img src=x onerror=alert("st")>'
            xss_dist = '<script>alert("dist")</script>'

            at = AppTest.from_file(os.path.join(ROOT_DIR, "app.py"), default_timeout=60)
            at.session_state["_history_db_path"] = test_db
            at.run(timeout=60)
            at.button(key="nav_Crop_Yield_Prediction").click().run(timeout=60)
            assert not at.exception

            at.selectbox(key="yield_crop").set_value("Rice")
            at.selectbox(key="yield_state").set_value("Other (Custom Input)").run(timeout=60)
            at.text_input(key="yield_custom_state").set_value(xss_state)
            at.text_input(key="yield_custom_district").set_value(xss_dist)
            at.selectbox(key="yield_season").set_value("Kharif")
            at.number_input(key="yield_area").set_value(3.0)
            at.button(key="yield_predict_btn").click().run(timeout=60)
            assert not at.exception, f"Yield exception: {at.exception}"

            md_html = _all_markdown(at)
            has_raw_img = '<img src=x' in md_html
            has_raw_script = '<script>alert("dist")</script>' in md_html
            has_escaped_dist = html.escape(xss_dist, quote=True) in md_html
            has_escaped_state = html.escape(xss_state, quote=True) in md_html

            ok1 = (not has_raw_img) and (not has_raw_script) and has_escaped_dist and has_escaped_state
            record(
                "1. SEC-HIGH-01: Yield custom HTML/XSS inputs escaped in result card",
                ok1,
                f"raw_img={has_raw_img}, raw_script={has_raw_script}, escaped_ok={has_escaped_dist and has_escaped_state}",
            )
        except Exception:
            record("1. SEC-HIGH-01: Yield custom HTML/XSS inputs escaped", False, traceback.format_exc())

        # ── TEST 2: SEC-HIGH-01 Price Custom Input HTML Injection Escaping ────
        try:
            xss_var = '<svg onload=alert(1)>'
            xss_p_state = '<b>BadState</b>'
            xss_p_dist = '<script>p_dist()</script>'
            xss_mkt = '<a href="javascript:alert(2)">BadMkt</a>'

            at.button(key="nav_Crop_Price_Prediction").click().run(timeout=60)
            assert not at.exception
            at.selectbox(key="price_crop").set_value("Onion").run(timeout=60)
            at.selectbox(key="price_variety").set_value("Other (Custom Input)").run(timeout=60)
            at.text_input(key="price_custom_variety").set_value(xss_var)
            at.selectbox(key="price_state").set_value("Other (Custom Input)").run(timeout=60)
            at.text_input(key="price_custom_state").set_value(xss_p_state)
            at.text_input(key="price_custom_district").set_value(xss_p_dist)
            at.text_input(key="price_custom_market").set_value(xss_mkt)
            at.date_input(key="price_date").set_value(datetime.date(2026, 4, 15))
            at.button(key="price_predict_btn").click().run(timeout=60)
            assert not at.exception, f"Price exception: {at.exception}"

            md_html = _all_markdown(at)
            raw_leaked = any(tok in md_html for tok in [xss_var, xss_p_state, xss_p_dist, '<a href="javascript:'])
            escaped_present = all(
                html.escape(tok, quote=True) in md_html
                for tok in [xss_var, xss_p_state, xss_p_dist, xss_mkt]
            )
            ok2 = (not raw_leaked) and escaped_present
            record(
                "2. SEC-HIGH-01: Price custom HTML/XSS inputs escaped in result card",
                ok2,
                f"raw_leaked={raw_leaked}, escaped_present={escaped_present}",
            )
        except Exception:
            record("2. SEC-HIGH-01: Price custom HTML/XSS inputs escaped", False, traceback.format_exc())

        # ── TEST 3: SEC-HIGH-01 Malicious SQLite-Backed Recent Activity Escaped ─
        try:
            db_evil_payload = '<div onclick="evil()">InjectedMkt</div>'
            db_evil_state = '<script>alert("stored_xss")</script>'
            hs.insert_prediction(
                prediction_type="Price",
                crop="Potato",
                state=db_evil_state,
                district='<iframe src="http://evil.invalid">',
                market=db_evil_payload,
                prediction_date="2026-04-20",
                predicted_value=1425.50,
                unit="₹/quintal",
                model_name="LightGBM Regressor",
                db_path=test_db,
            )
            ds.invalidate_dashboard_cache()

            at_dash = AppTest.from_file(os.path.join(ROOT_DIR, "app.py"), default_timeout=60)
            at_dash.session_state["_history_db_path"] = test_db
            at_dash.run(timeout=60)
            assert not at_dash.exception, f"Dashboard exception: {at_dash.exception}"

            dash_md = _all_markdown(at_dash)
            raw_db_xss = any(
                tok in dash_md
                for tok in [db_evil_payload, db_evil_state, '<iframe src=', '<img src=x']
            )
            escaped_db_ok = (
                html.escape(db_evil_payload, quote=True) in dash_md
                and html.escape(db_evil_state, quote=True) in dash_md
                and html.escape('<iframe src="http://evil.invalid">', quote=True) in dash_md
            )
            ok3 = (not raw_db_xss) and escaped_db_ok
            record(
                "3. SEC-HIGH-01: Untrusted SQLite-backed activity rows escaped on Dashboard",
                ok3,
                f"raw_db_xss={raw_db_xss}, escaped_db_ok={escaped_db_ok}",
            )
        except Exception:
            record("3. SEC-HIGH-01: SQLite-backed activity escaping", False, traceback.format_exc())

        # ── TEST 4: Regression — Normal Agricultural Names & Existing Predictions ─
        try:
            clean_db = os.path.join(tmpdir, "clean_normal.db")
            hs.init_history_db(clean_db)
            at_norm = AppTest.from_file(os.path.join(ROOT_DIR, "app.py"), default_timeout=60)
            at_norm.session_state["_history_db_path"] = clean_db
            at_norm.run(timeout=60)

            at_norm.button(key="nav_Crop_Yield_Prediction").click().run(timeout=60)
            at_norm.button(key="yield_example_btn").click().run(timeout=60)
            at_norm.button(key="yield_predict_btn").click().run(timeout=60)
            assert not at_norm.exception

            md_norm_y = _all_markdown(at_norm)
            y_res = pe.predict_crop_yield("Rice", "Telangana", "Warangal", "Kharif", 4.5)
            norm_yield_ok = ("Warangal, Telangana" in md_norm_y) and (f"{y_res['predicted_yield_mt_ha']:.2f}" in md_norm_y)

            at_norm.button(key="nav_Dashboard").click().run(timeout=60)
            assert not at_norm.exception
            md_norm_dash = _all_markdown(at_norm)
            norm_dash_ok = ("Warangal, Telangana" in md_norm_dash) and ("Rice" in md_norm_dash)

            record(
                "4. Regression: Normal locations, UI markup & model outputs preserved",
                norm_yield_ok and norm_dash_ok,
                f"norm_yield_ok={norm_yield_ok}, norm_dash_ok={norm_dash_ok}",
            )
        except Exception:
            record("4. Normal rendering regression", False, traceback.format_exc())

    # ── TEST 5: CFG-HIGH-01 .gitignore Exclusions & Runtime Preservation ─────
    try:
        must_ignore = [
            "data/prediction_history.db",
            "data/prediction_history.db-wal",
            "data/prediction_history.db-shm",
            "__pycache__/app.cpython-313.pyc",
            "services/__pycache__/prediction_engine.cpython-313.pyc",
            ".env",
            ".env.production",
            ".streamlit/secrets.toml",
            "catboost_info/learn/events.out.tfevents",
            ".venv/Scripts/python.exe",
            "datasets/raw/mandi_daily_2025.parquet",
            "datasets/processed/mandi_prices_all_years.parquet",
            "datasets/processed/crop_yield_cleaned.csv",
            "datasets/reports/crop_yield_excluded_records.csv",
            "ml_training/saved_models/price_random_forest_regressor.joblib",
            "ml_training/saved_models/yield_random_forest_regressor.joblib",
            "ml_training/saved_models/price_catboost_regressor.joblib",
            "ml_training/saved_models/yield_catboost_regressor.joblib",
            "ml_training/saved_models/price_xgboost_regressor.joblib",
            "ml_training/features/crop_price_test.parquet",
            "ml_training/features/crop_yield_train.parquet",
        ]
        must_keep = [
            "app.py",
            "requirements.txt",
            ".gitignore",
            ".streamlit/config.toml",
            "ml_training/saved_models/yield_xgboost_regressor.joblib",
            "ml_training/saved_models/price_lightgbm_regressor.joblib",
            "ml_training/saved_models/yield_categorical_encoders.json",
            "ml_training/saved_models/price_categorical_encoders.json",
            "ml_training/saved_models/yield_district_area_baseline.parquet",
            "ml_training/saved_models/price_district_season_fallback.parquet",
            "ml_training/features/crop_price_train.parquet",
            "ml_training/features/crop_yield_feature_pipeline.json",
            "ml_training/features/crop_price_feature_pipeline.json",
            "ml_training/results/crop_yield_model_metrics.json",
            "ml_training/results/crop_price_model_metrics.json",
            "ml_training/results/model_evaluation_audit.json",
            "datasets/processed/mandi_prices_selected_crops.parquet",
            "datasets/processed/crop_yield_cleaned.parquet",
        ]

        missed_ignores = [p for p in must_ignore if not _git_check_ignored(p)]
        wrongly_ignored = [p for p in must_keep if _git_check_ignored(p)]
        missing_on_disk = [p for p in must_keep if not os.path.exists(os.path.join(ROOT_DIR, p))]
        artifacts_ok = all(pe.validate_artifacts_exist().values())

        ok5 = (not missed_ignores) and (not wrongly_ignored) and (not missing_on_disk) and artifacts_ok
        record(
            "5. CFG-HIGH-01: .gitignore coverage & required runtime artifact preservation",
            ok5,
            f"missed_ignores={missed_ignores}, wrongly_ignored={wrongly_ignored}, missing_on_disk={missing_on_disk}, artifacts_ok={artifacts_ok}",
        )
    except Exception:
        record("5. CFG-HIGH-01: .gitignore & artifact preservation", False, traceback.format_exc())

    passed_cnt = sum(1 for _, ok, _ in RESULTS if ok)
    total_cnt = len(RESULTS)
    failed_cnt = total_cnt - passed_cnt
    print("\n" + "=" * 80)
    print(f"PHASE 5 STEP 2 TEST SUMMARY: {passed_cnt}/{total_cnt} PASSED, {failed_cnt} FAILED")
    print("=" * 80)
    return 0 if failed_cnt == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
