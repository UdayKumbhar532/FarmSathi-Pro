"""
FarmSathi Pro – Phase 5, Step 4: Low-Severity Remediation Test Suite
====================================================================
Verifies:
  1. SEC-LOW-01: UI error messages do not leak local filesystem paths, usernames,
     or raw internals while logging full diagnostics locally to logs/farmsathi.log.
  2. SEC-LOW-02: Excessive (>100 char), control-char, or empty custom inputs are
     rejected cleanly while preserving normal 50-char agricultural names.
  3. CFG-LOW-01: .streamlit/config.toml has valid production [client], [server],
     and [browser] settings with zero secrets.
  4. CFG-LOW-02: Test-only session_state path overrides are ignored in default
     production mode (FARMSATHI_TEST_MODE unset) and allowed only when explicitly enabled.
  5. DEP-LOW-01: Unused runtime dependencies removed (statsmodels), dev tools
     isolated in requirements-dev.txt (catboost, psutil, pip-audit), runtime
     imports verified clean, and pip check passes.
"""
from __future__ import annotations

import os
import sys
import ast
import tomllib
import pathlib
import tempfile
import subprocess
import traceback

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from streamlit.testing.v1 import AppTest

import services.prediction_engine as pe
import services.history_service as hs
from utils.helpers import LOG_FILE, get_test_path_override

RESULTS: list[tuple[str, bool, str]] = []


def record(name: str, passed: bool, details: str = "") -> None:
    RESULTS.append((name, passed, details))
    status = "PASS" if passed else "FAIL"
    print(f"  [{status}] {name}" + (f" -> {details}" if details else ""))


def main() -> int:
    print("=" * 80)
    print("FARMSATHI PRO: PHASE 5 STEP 4 — LOW-SEVERITY REMEDIATION TESTS")
    print("=" * 80)

    # ── TEST 1: CFG-LOW-02 Production Mode Ignores session_state Test Overrides ─
    orig_test_mode = os.environ.pop("FARMSATHI_TEST_MODE", None)
    try:
        at_prod = AppTest.from_file(os.path.join(ROOT_DIR, "app.py"), default_timeout=60)
        at_prod.session_state["_yield_parquet_path"] = r"C:\Users\secret_user\evil_missing.parquet"
        at_prod.session_state["_price_parquet_path"] = r"C:\Users\secret_user\evil_missing_p.parquet"
        at_prod.session_state["_market_parquet_path"] = r"C:\Users\secret_user\evil_missing_m.parquet"
        at_prod.run(timeout=60)
        dash_ok = (not at_prod.exception) and (len(at_prod.error) == 0)

        at_prod.button(key="nav_Market_Insights").click().run(timeout=60)
        mkt_ok = (not at_prod.exception) and (len(at_prod.error) == 0)

        ok1 = dash_ok and mkt_ok
        record(
            "1. CFG-LOW-02: Production mode rejects unauthorized session_state path overrides",
            ok1,
            f"dash_ok={dash_ok}, mkt_ok={mkt_ok}",
        )
    except Exception:
        record("1. CFG-LOW-02: Override isolation", False, traceback.format_exc())
    finally:
        if orig_test_mode is not None:
            os.environ["FARMSATHI_TEST_MODE"] = orig_test_mode

    # Enable explicit test mode for isolated error/path tests below
    os.environ["FARMSATHI_TEST_MODE"] = "1"

    # ── TEST 2: SEC-LOW-01 UI Errors Redact Internal Paths & Log Locally ────
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            corrupt_db = os.path.join(tmpdir, "sensitive_username_marker_corrupt.db")
            pathlib.Path(corrupt_db).write_bytes(b"NOT_SQLITE_BINARY_DATA")
            missing_y = os.path.join(tmpdir, "sensitive_username_marker_y.parquet")
            missing_p = os.path.join(tmpdir, "sensitive_username_marker_p.parquet")
            missing_m = os.path.join(tmpdir, "sensitive_username_marker_m.parquet")
            missing_json = os.path.join(tmpdir, "sensitive_username_marker_metrics.json")

            at_err = AppTest.from_file(os.path.join(ROOT_DIR, "app.py"), default_timeout=60)
            at_err.session_state["_history_db_path"] = corrupt_db
            at_err.session_state["_yield_parquet_path"] = missing_y
            at_err.session_state["_price_parquet_path"] = missing_p
            at_err.session_state["_market_parquet_path"] = missing_m
            at_err.session_state["_yield_metrics_path"] = missing_json
            at_err.run(timeout=60)

            collected_errors = [e.value for e in at_err.error]
            for nav_key in ("Market_Insights", "Model_Analytics", "Prediction_History", "Reports"):
                at_err.button(key=f"nav_{nav_key}").click().run(timeout=60)
                collected_errors.extend(e.value for e in at_err.error)

            leaked_tokens = []
            sensitive_markers = ["C:\\", "Users\\", "sensitive_username_marker", "udayr", ".parquet", ".db", ".json"]
            for err_txt in collected_errors:
                for tok in sensitive_markers:
                    if tok.lower() in err_txt.lower():
                        leaked_tokens.append(f"{tok} in {err_txt[:80]}")

            log_written = LOG_FILE.exists() and ("sensitive_username_marker" in LOG_FILE.read_text(encoding="utf-8"))
            ok2 = (len(collected_errors) >= 8) and (not leaked_tokens) and log_written
            record(
                "2. SEC-LOW-01: Safe UI errors hide paths/usernames while logging locally",
                ok2,
                f"ui_errors={len(collected_errors)}, leaked={leaked_tokens}, log_written={log_written}",
            )
    except Exception:
        record("2. SEC-LOW-01: Safe UI errors", False, traceback.format_exc())

    # ── TEST 3: SEC-LOW-02 Custom Text Length Validation (Service & UI) ──────
    try:
        too_long = "X" * 101
        ctrl_str = "Bad\nState"

        def raises_val(fn, *args, **kwargs):
            try:
                fn(*args, **kwargs)
                return False
            except ValueError:
                return True

        y_len_blk = raises_val(pe.predict_crop_yield, "Rice", too_long, "Warangal", "Kharif", 2.0)
        y_ctrl_blk = raises_val(pe.predict_crop_yield, "Rice", ctrl_str, "Warangal", "Kharif", 2.0)
        p_len_blk = raises_val(pe.predict_crop_price, "Onion", "Maharashtra", "Nashik", too_long)
        p_var_blk = raises_val(pe.predict_crop_price, "Onion", "Maharashtra", "Nashik", "Lasalgaon", variety=too_long)

        with tempfile.TemporaryDirectory() as tmpdir:
            db_l = os.path.join(tmpdir, "len_test.db")
            db_len_blk = raises_val(
                hs.insert_prediction, "Yield", "Rice", too_long, "Warangal", "2026-04-15", 3.1, "MT/ha", "XGB", db_path=db_l
            )

        # Normal 50-char agricultural mandi name MUST still work
        long_valid_mkt = "Deulgaon Raja Balaji Agro Marketing Private Market"
        p_valid = pe.predict_crop_price("Onion", "Maharashtra", "Buldhana", long_valid_mkt, arrival_date="2026-04-15")

        # UI max_chars check
        y_src = pathlib.Path(ROOT_DIR, "pages", "p2_yield.py").read_text(encoding="utf-8")
        p_src = pathlib.Path(ROOT_DIR, "pages", "p3_price.py").read_text(encoding="utf-8")
        h_src = pathlib.Path(ROOT_DIR, "pages", "p6_history.py").read_text(encoding="utf-8")
        ui_max_chars_ok = (
            y_src.count("max_chars=MAX_TEXT_FIELD_LEN") == 3
            and p_src.count("max_chars=MAX_TEXT_FIELD_LEN") == 5
            and ("max_chars=100" in h_src)
        )

        ok3 = (
            y_len_blk and y_ctrl_blk and p_len_blk and p_var_blk and db_len_blk
            and p_valid["predicted_modal_price_rs_qtl"] > 0
            and ui_max_chars_ok
        )
        record(
            "3. SEC-LOW-02: Excessive (>100 char) & control inputs rejected; normal 50-char inputs preserved",
            ok3,
            f"blocked=(y={y_len_blk}, p={p_len_blk}, db={db_len_blk}), valid_50ch={p_valid['predicted_modal_price_rs_qtl']}, ui_caps={ui_max_chars_ok}",
        )
    except Exception:
        record("3. SEC-LOW-02: Text length validation", False, traceback.format_exc())

    # ── TEST 4: CFG-LOW-01 Streamlit Production Config Validation ────────────
    try:
        cfg_path = pathlib.Path(ROOT_DIR, ".streamlit", "config.toml")
        cfg = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
        client_ok = (
            cfg.get("client", {}).get("showErrorDetails") == "none"
            and cfg.get("client", {}).get("toolbarMode") == "viewer"
        )
        server_ok = (
            cfg.get("server", {}).get("headless") is True
            and cfg.get("server", {}).get("enableCORS") is True
            and cfg.get("server", {}).get("enableXsrfProtection") is True
            and cfg.get("server", {}).get("maxUploadSize") == 5
        )
        browser_ok = cfg.get("browser", {}).get("gatherUsageStats") is False
        ok4 = client_ok and server_ok and browser_ok
        record(
            "4. CFG-LOW-01: .streamlit/config.toml production [client]/[server]/[browser] verified",
            ok4,
            f"client={cfg.get('client')}, server={cfg.get('server')}",
        )
    except Exception:
        record("4. CFG-LOW-01: Streamlit config", False, traceback.format_exc())

    # ── TEST 5: DEP-LOW-01 Dependency Cleanup & Runtime Imports Check ────────
    try:
        runtime_files = (
            [pathlib.Path(ROOT_DIR, "app.py")]
            + sorted(pathlib.Path(ROOT_DIR, "pages").glob("*.py"))
            + sorted(pathlib.Path(ROOT_DIR, "services").glob("*.py"))
            + sorted(pathlib.Path(ROOT_DIR, "components").glob("*.py"))
            + sorted(pathlib.Path(ROOT_DIR, "utils").glob("*.py"))
        )
        mods: set[str] = set()
        for fp in runtime_files:
            tree = ast.parse(fp.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    mods.update(a.name.split(".")[0] for a in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                    mods.add(node.module.split(".")[0])

        req_txt = pathlib.Path(ROOT_DIR, "requirements.txt").read_text(encoding="utf-8")
        dev_txt = pathlib.Path(ROOT_DIR, "requirements-dev.txt").read_text(encoding="utf-8")
        no_unused_runtime_mods = not (mods & {"statsmodels", "catboost", "psutil", "pip_audit"})
        no_statsmodels_in_req = "statsmodels" not in req_txt
        dev_has_audit_and_train = all(pkg in dev_txt for pkg in ("catboost", "psutil", "pip-audit"))
        pip_chk = subprocess.run(["pip", "check"], capture_output=True, text=True)

        ok5 = no_unused_runtime_mods and no_statsmodels_in_req and dev_has_audit_and_train and (pip_chk.returncode == 0)
        record(
            "5. DEP-LOW-01: Unused runtime deps removed, dev tools separated & pip check clean",
            ok5,
            f"no_unused={no_unused_runtime_mods}, no_stats={no_statsmodels_in_req}, dev_ok={dev_has_audit_and_train}, pip_chk={pip_chk.returncode}",
        )
    except Exception:
        record("5. DEP-LOW-01: Dependency cleanup", False, traceback.format_exc())

    passed_cnt = sum(1 for _, ok, _ in RESULTS if ok)
    total_cnt = len(RESULTS)
    failed_cnt = total_cnt - passed_cnt
    print("\n" + "=" * 80)
    print(f"PHASE 5 STEP 4 TEST SUMMARY: {passed_cnt}/{total_cnt} PASSED, {failed_cnt} FAILED")
    print("=" * 80)
    return 0 if failed_cnt == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
