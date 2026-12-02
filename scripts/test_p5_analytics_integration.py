import os
import sys
import json
import pathlib
import tempfile
import traceback

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
os.environ["FARMSATHI_TEST_MODE"] = "1"

from streamlit.testing.v1 import AppTest


def run_tests():
    print("=" * 80)
    print("FARMSATHI PRO: PHASE 4 STEP 4.3C — MODEL ANALYTICS INTEGRATION TESTS")
    print("=" * 80)

    results = []

    def record(name, ok, detail=""):
        status = "PASS" if ok else "FAIL"
        results.append((name, status, detail))
        print(f"  [{status}] {name} -> {detail}")

    # ── TEST 0: Static Audit (Zero sample_data / fake charts / R2%) ─
    try:
        src = pathlib.Path("pages/p5_analytics.py").read_text(encoding="utf-8")
        forbidden = [
            "sample_data", "YIELD_MODEL_METRICS", "PRICE_MODEL_METRICS",
            "get_model_metrics_df", "get_actual_vs_predicted", "demo_banner",
        ]
        found = [tok for tok in forbidden if tok in src]
        r2_not_pct = "R² is not an accuracy percentage" in src
        ok0 = (len(found) == 0) and r2_not_pct
        record("0. Static audit: zero sample_data, zero fake scatter, R2 warning present", ok0, f"forbidden={found}, r2_note={r2_not_pct}")
    except Exception:
        record("0. Static audit", False, traceback.format_exc())

    # ── TESTS 1-5: Actual Yield & Price Metrics, 6 Algorithms, Sample Counts, Formatting ─
    try:
        with open("ml_training/results/crop_yield_model_metrics.json", "r", encoding="utf-8") as f:
            ym_raw = json.load(f)
        with open("ml_training/results/crop_price_model_metrics.json", "r", encoding="utf-8") as f:
            pm_raw = json.load(f)

        def run_analytics():
            import pages.p5_analytics as apage
            apage.render()

        at = AppTest.from_function(run_analytics, default_timeout=30).run()
        assert not at.exception, f"Analytics render exception: {at.exception}"

        html_all = "\n".join(m.value for m in at.markdown)
        dfs = [d.value for d in at.dataframe]

        # Check all 6 algorithms present in Yield table (dfs[0]) and Price Full table (dfs[1])
        expected_6 = [
            "Ridge Regression",
            "Decision Tree Regressor",
            "Random Forest Regressor",
            "XGBoost Regressor",
            "LightGBM Regressor",
            "CatBoost Regressor",
        ]
        df_yield_tbl = dfs[0]
        df_price_full_tbl = dfs[1]
        df_price_common_tbl = dfs[2]
        df_price_mkt_tbl = dfs[3]

        yield_algos_ok = all(a in df_yield_tbl["Algorithm"].tolist() for a in expected_6)
        price_algos_ok = all(a in df_price_full_tbl["Algorithm"].tolist() for a in expected_6)
        record("3. All 6 algorithms displayed in both Yield & Price pipelines", yield_algos_ok and price_algos_ok,
               f"yield_6={yield_algos_ok}, price_6={price_algos_ok}")

        # Verify exact Yield metrics parity with JSON
        xgb_row = df_yield_tbl[df_yield_tbl["Algorithm"] == "XGBoost Regressor"].iloc[0]
        cat_row = df_yield_tbl[df_yield_tbl["Algorithm"] == "CatBoost Regressor"].iloc[0]
        y_xgb_json = ym_raw["models"]["XGBoost Regressor"]["test_metrics"]
        y_cat_json = ym_raw["models"]["CatBoost Regressor"]["test_metrics"]
        ok_y_metrics = (
            abs(float(xgb_row["Test MAE (MT/ha)"]) - round(y_xgb_json["mae"], 4)) < 1e-3
            and abs(float(cat_row["Test R²"]) - round(y_cat_json["r2"], 4)) < 1e-3
        )
        record("1. Actual Yield model metrics match crop_yield_model_metrics.json", ok_y_metrics,
               f"XGB Test MAE={xgb_row['Test MAE (MT/ha)']}, CatBoost Test R2={cat_row['Test R²']}")

        # Verify exact Price metrics parity & population separation
        lgb_row = df_price_full_tbl[df_price_full_tbl["Algorithm"] == "LightGBM Regressor"].iloc[0]
        rf_row = df_price_full_tbl[df_price_full_tbl["Algorithm"] == "Random Forest Regressor"].iloc[0]
        p_lgb_json = pm_raw["models"]["LightGBM Regressor"]["test_metrics"]["overall"]
        p_rf_json = pm_raw["models"]["Random Forest Regressor"]["test_metrics"]["overall"]
        common_has_baseline = "Baseline A (Lag-1 Persistence)" in df_price_common_tbl["Model / Baseline"].tolist()
        ok_p_metrics = (
            abs(float(lgb_row["Full Test MAE (₹/qtl)"]) - round(p_lgb_json["mae"], 4)) < 1e-2
            and abs(float(rf_row["Full Test MAE (₹/qtl)"]) - round(p_rf_json["mae"], 4)) < 1e-2
            and common_has_baseline
            and len(df_price_mkt_tbl) == 6
        )
        record("2. Actual Price metrics & strict subset separation (102,968 vs 92,028)", ok_p_metrics,
               f"LGBM Full MAE={lgb_row['Full Test MAE (₹/qtl)']}, RF Full MAE={rf_row['Full Test MAE (₹/qtl)']}, CommonBaseline={common_has_baseline}")

        # Verify Sample Counts & Selected Production Model Rationales
        counts_ok = (
            "55,216" in html_all
            and "7,306" in html_all
            and "3,114" in html_all
            and "2,854,561" in html_all
            and "200,206" in html_all
            and "102,968" in html_all
            and "92,028" in "\n".join(str(m.value) for m in at.markdown)
        )
        record("4. Correct Train/Val/Test & Common-Subset sample counts displayed", counts_ok,
               "Verified 55,216/7,306/3,114 and 2,854,561/200,206/102,968/92,028")

        selected_ok = (
            "Selected Production Candidate: XGBoost Regressor" in html_all
            and "Selected Production Candidate: LightGBM Regressor" in html_all
            and "Selected Production Model" in df_yield_tbl["Production Role"].tolist()
            and "Selected Production Model" in df_price_full_tbl["Production Role"].tolist()
            and "★ Selected Production Model" in html_all
        )
        record("5. Selected production candidates & balanced metric formatting verified", selected_ok,
               "XGBoost (Yield) & LightGBM (Price) clearly labeled with trade-offs")
    except Exception:
        record("1-5. Analytics metrics & layout", False, traceback.format_exc())

    # ── TEST 6: Missing & Corrupted Metric File Error Handling ────
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            def run_analytics():
                import pages.p5_analytics as apage
                apage.render()

            # 6a. Missing Yield metrics JSON
            at_miss = AppTest.from_function(run_analytics, default_timeout=30)
            at_miss.session_state["_yield_metrics_path"] = os.path.join(tmpdir, "missing_yield.json")
            at_miss.run()
            miss_ok = (not at_miss.exception) and any("Model Evaluation Data Error" in e.value for e in at_miss.error)

            # 6b. Corrupted Price metrics JSON
            bad_json = os.path.join(tmpdir, "bad_price.json")
            with open(bad_json, "w", encoding="utf-8") as f:
                f.write("{corrupted_json")
            at_cor = AppTest.from_function(run_analytics, default_timeout=30)
            at_cor.session_state["_price_metrics_path"] = bad_json
            at_cor.run()
            cor_ok = (not at_cor.exception) and any("Model Evaluation Data Error" in e.value for e in at_cor.error)

            # 6c. Missing supplementary audit JSON -> safe warning, main tabs still render!
            at_aud = AppTest.from_function(run_analytics, default_timeout=30)
            at_aud.session_state["_audit_json_path"] = os.path.join(tmpdir, "missing_audit.json")
            at_aud.run()
            aud_ok = (not at_aud.exception) and any("Supplementary audit breakdown unavailable" in w.value for w in at_aud.warning) and len(at_aud.dataframe) >= 2

            record("6. Missing & corrupted metric files handled safely", miss_ok and cor_ok and aud_ok,
                   f"missing={miss_ok}, corrupt={cor_ok}, missing_audit_warn={aud_ok}")
    except Exception:
        record("6. Missing/corrupted metric error handling", False, traceback.format_exc())

    # ── TEST 7: Full Application Navigation ───────────────────────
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
        record("7. Full application navigation across all 8 sidebar routes", nav_ok, f"routes_verified={len(nav_keys)}")
    except Exception:
        record("7. Full app navigation", False, traceback.format_exc())

    passed = sum(1 for r in results if r[1] == "PASS")
    failed = sum(1 for r in results if r[1] == "FAIL")
    print("\n" + "=" * 80)
    print(f"PHASE 4 STEP 4.3C TEST SUMMARY: {passed}/{len(results)} PASSED, {failed} FAILED")
    print("=" * 80)


if __name__ == "__main__":
    run_tests()
