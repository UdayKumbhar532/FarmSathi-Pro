"""
FarmSathi Pro – Phase 5, Step 3: Medium-Severity Remediation Test Suite
=======================================================================
Verifies:
  1. SEC-MED-01: Valid model artifacts pass SHA-256 verification & load cleanly.
  2. SEC-MED-01: Modified, corrupted, or missing-manifest artifacts are rejected
     by verify_model_artifact_hash BEFORE joblib.load() is ever invoked.
  3. SEC-MED-02: CSV formula payloads (=, +, -, @, whitespace/control prefixes)
     are neutralized while numeric values, dates, column headers & normal text
     remain untouched.
  4. SEC-MED-02: End-to-end CSV export generators in pages/p6_history.py and
     pages/p7_reports.py sanitize adversarial database strings cleanly.
  5. DEP-MED-01: requirements.txt has bounded lower+upper specs satisfied by
     installed packages, constraints.txt matches installed versions, and pip check passes.
  6. DEP-MED-02: Zero remaining deprecated `use_container_width` occurrences
     across runtime app/pages/services/components/utils.
"""
from __future__ import annotations

import os
import sys
import io
import csv
import json
import pathlib
import tempfile
import subprocess
import importlib.metadata as importlib_meta
import traceback

import joblib
import pandas as pd
from packaging.requirements import Requirement
from packaging.version import Version

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import services.prediction_engine as pe
from utils.formatting import sanitize_csv_cell, sanitize_dataframe_for_csv

RESULTS: list[tuple[str, bool, str]] = []


def record(name: str, passed: bool, details: str = "") -> None:
    RESULTS.append((name, passed, details))
    status = "PASS" if passed else "FAIL"
    print(f"  [{status}] {name}" + (f" -> {details}" if details else ""))


def main() -> int:
    print("=" * 80)
    print("FARMSATHI PRO: PHASE 5 STEP 3 — MEDIUM-SEVERITY REMEDIATION TESTS")
    print("=" * 80)

    # ── TEST 1: SEC-MED-01 Valid Model Hashes Load Cleanly ───────────────────
    try:
        art = pe.validate_artifacts_exist()
        manifest = pe.load_model_hash_manifest()
        sha_y = pe.verify_model_artifact_hash("yield_model", pe.YIELD_MODEL_PATH)
        sha_p = pe.verify_model_artifact_hash("price_model", pe.PRICE_MODEL_PATH)
        y_res = pe.predict_crop_yield("Rice", "Telangana", "Warangal", "Kharif", 4.5)
        p_res = pe.predict_crop_price(
            "Onion", "Maharashtra", "Nashik", "Lasalgaon APMC",
            variety="Nasik", grade="FAQ", arrival_date="2026-04-15",
            recent_modal_price=1850.0, days_since_last_arrival=1.0,
        )
        ok1 = (
            art.get("model_hash_manifest") is True
            and sha_y == manifest["yield_model"]
            and sha_p == manifest["price_model"]
            and y_res["predicted_yield_mt_ha"] > 0
            and p_res["predicted_modal_price_rs_qtl"] > 0
        )
        record(
            "1. SEC-MED-01: Valid production .joblib artifacts pass SHA-256 & predict",
            ok1,
            f"yield_sha={sha_y[:12]}..., price_sha={sha_p[:12]}..., y={y_res['predicted_yield_mt_ha']}, p={p_res['predicted_modal_price_rs_qtl']}",
        )
    except Exception:
        record("1. SEC-MED-01: Valid model hashes", False, traceback.format_exc())

    # ── TEST 2: SEC-MED-01 Altered/Corrupted Models Rejected BEFORE joblib.load ─
    orig_y = pe.YIELD_MODEL_PATH
    orig_p = pe.PRICE_MODEL_PATH
    orig_joblib_load = joblib.load
    load_calls = 0

    def spy_joblib_load(*args, **kwargs):
        nonlocal load_calls
        load_calls += 1
        return orig_joblib_load(*args, **kwargs)

    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            tampered_y = os.path.join(tmpdir, "tampered_yield.joblib")
            tampered_p = os.path.join(tmpdir, "tampered_price.joblib")
            pathlib.Path(tampered_y).write_bytes(b"TAMPERED_PICKLE_PAYLOAD_ATTACK")
            pathlib.Path(tampered_p).write_bytes(b"CORRUPTED_LIGHTGBM_BYTES_1234")

            bad_manifest = os.path.join(tmpdir, "bad_manifest.json")
            pathlib.Path(bad_manifest).write_text("{not valid json", encoding="utf-8")

            joblib.load = spy_joblib_load

            # Direct verification test
            rejected_y = False
            try:
                pe.verify_model_artifact_hash("yield_model", tampered_y)
            except pe.ModelIntegrityError:
                rejected_y = True

            rejected_p = False
            try:
                pe.verify_model_artifact_hash("price_model", tampered_p)
            except pe.ModelIntegrityError:
                rejected_p = True

            # Inference path with tampered artifact on disk (cache cleared on loader too)
            pe.YIELD_MODEL_PATH = tampered_y
            if hasattr(pe.load_yield_model, "clear"):
                pe.load_yield_model.clear()
            elif hasattr(pe.load_yield_model, "cache_clear"):
                pe.load_yield_model.cache_clear()

            rejected_inf_y = False
            try:
                pe.predict_crop_yield("Rice", "Telangana", "Warangal", "Kharif", 4.5)
            except pe.ModelIntegrityError:
                rejected_inf_y = True

            pe.PRICE_MODEL_PATH = tampered_p
            if hasattr(pe.load_price_model, "clear"):
                pe.load_price_model.clear()
            elif hasattr(pe.load_price_model, "cache_clear"):
                pe.load_price_model.cache_clear()

            rejected_inf_p = False
            try:
                pe.predict_crop_price("Onion", "Maharashtra", "Nashik", "Lasalgaon")
            except pe.ModelIntegrityError:
                rejected_inf_p = True

            # Bad / missing manifest test
            rejected_bad_manifest = False
            try:
                pe.load_model_hash_manifest(bad_manifest)
            except pe.ModelIntegrityError:
                rejected_bad_manifest = True

            rejected_missing_manifest = False
            try:
                pe.load_model_hash_manifest(os.path.join(tmpdir, "missing.json"))
            except FileNotFoundError:
                rejected_missing_manifest = True

            ok2 = (
                rejected_y and rejected_p
                and rejected_inf_y and rejected_inf_p
                and rejected_bad_manifest and rejected_missing_manifest
                and load_calls == 0
            )
            record(
                "2. SEC-MED-01: Tampered/corrupted artifacts rejected BEFORE joblib.load()",
                ok2,
                f"load_calls={load_calls}, rej_y={rejected_y}, rej_p={rejected_p}, rej_inf_y={rejected_inf_y}, rej_inf_p={rejected_inf_p}",
            )
    except Exception:
        record("2. SEC-MED-01: Altered model rejection", False, traceback.format_exc())
    finally:
        joblib.load = orig_joblib_load
        pe.YIELD_MODEL_PATH = orig_y
        pe.PRICE_MODEL_PATH = orig_p
        for fn in (pe.load_yield_model, pe.load_price_model):
            if hasattr(fn, "clear"):
                fn.clear()
            elif hasattr(fn, "cache_clear"):
                fn.cache_clear()

    # ── TEST 3: SEC-MED-02 CSV Formula Sanitization & Numeric Preservation ─────
    try:
        dangerous = [
            "=CMD|'/C calc'!A0",
            "+1+1",
            "-10+20",
            "@SUM(1+1)*cmd|' /C calc'!A0",
            "\t=1+1",
            "  +HYPERLINK(\"http://x\",\"click\")",
            "\r-2+3",
            "\n@EXEC",
        ]
        safe_prefixed = all(str(sanitize_csv_cell(s)).startswith("'") for s in dangerous)

        # Normal strings, dates & numeric values must stay untouched
        unchanged_items = [
            "Rice",
            "Arhar/Tur",
            "Lasalgaon APMC",
            "2026-04-15",
            "Maharashtra",
            "—",
            -1.25,
            0,
            1850.5,
        ]
        unchanged_ok = all(sanitize_csv_cell(x) == x and type(sanitize_csv_cell(x)) is type(x) for x in unchanged_items)

        df_in = pd.DataFrame({
            "Prediction ID": ["YLD-01", "PRC-02"],
            "State": ["=1+1", "Telangana"],
            "Market": ["\t@SUM(A1)", "Lasalgaon APMC"],
            "Prediction Date": ["2026-04-15", "2026-04-16"],
            "Predicted Value": [-1.25, 1850.50],
        })
        df_san = sanitize_dataframe_for_csv(df_in)
        csv_buf = io.StringIO()
        df_san.to_csv(csv_buf, index=False)
        parsed = pd.read_csv(io.StringIO(csv_buf.getvalue()))

        ok3 = (
            safe_prefixed
            and unchanged_ok
            and pd.api.types.is_numeric_dtype(df_san["Predicted Value"])
            and parsed.loc[0, "State"] == "'=1+1"
            and parsed.loc[0, "Market"] == "'\t@SUM(A1)"
            and parsed.loc[1, "Market"] == "Lasalgaon APMC"
            and float(parsed.loc[0, "Predicted Value"]) == -1.25
            and float(parsed.loc[1, "Predicted Value"]) == 1850.50
        )
        record(
            "3. SEC-MED-02: CSV formula payloads neutralized & numeric values preserved",
            ok3,
            f"safe_prefixed={safe_prefixed}, unchanged_ok={unchanged_ok}, val0={parsed.loc[0, 'Predicted Value']}",
        )
    except Exception:
        record("3. SEC-MED-02: CSV formula sanitization", False, traceback.format_exc())

    # ── TEST 4: SEC-MED-02 End-to-End History & Reports CSV Builders ─────────
    try:
        import pages.p6_history as p6
        import pages.p7_reports as p7

        mock_hist = pd.DataFrame([
            {
                "prediction_id": "PRC-20260415-AAAA1111",
                "prediction_type": "Price",
                "crop": "Onion",
                "state": "=HYPERLINK(\"http://evil\",\"St\")",
                "district": "  +DistFormula",
                "market": "@SUM(A1:A2)",
                "prediction_date": "2026-04-15",
                "predicted_value": 1850.25,
                "unit": "₹/quintal",
                "model_name": "LightGBM Regressor",
                "created_at": "2026-04-15T10:00:00+00:00",
            },
            {
                "prediction_id": "YLD-20260415-BBBB2222",
                "prediction_type": "Yield",
                "crop": "Rice",
                "state": "Telangana",
                "district": "Warangal",
                "market": None,
                "prediction_date": "2026-04-15",
                "predicted_value": 3.10,
                "unit": "MT/ha",
                "model_name": "XGBoost Regressor",
                "created_at": "2026-04-15T10:05:00+00:00",
            },
        ])
        p6_csv = sanitize_dataframe_for_csv(p6._format_display_table(mock_hist)).to_csv(index=False)
        p7_price_csv = p7._generate_price_report_csv(p7._build_price_report_df(mock_hist.iloc[[0]]))
        p7_yield_csv = p7._generate_yield_report_csv(p7._build_yield_report_df(mock_hist.iloc[[1]]))
        p7_hist_csv = sanitize_dataframe_for_csv(p7._build_history_report_df(mock_hist)).to_csv(index=False)

        p6_parsed = pd.read_csv(io.StringIO(p6_csv))
        p7_hist_parsed = pd.read_csv(io.StringIO(p7_hist_csv))

        ok4 = (
            str(p6_parsed.loc[0, "State"]).startswith("'=")
            and str(p6_parsed.loc[0, "District"]).startswith("'  +")
            and str(p6_parsed.loc[0, "Market"]).startswith("'@")
            and float(p6_parsed.loc[0, "Predicted Value"]) == 1850.25
            and "'=HYPERLINK" in p7_price_csv
            and "3.1" in p7_yield_csv
            and str(p7_hist_parsed.loc[0, "Market / APMC"]).startswith("'@")
            and p7_hist_parsed.loc[1, "State"] == "Telangana"
        )
        record(
            "4. SEC-MED-02: p6_history & p7_reports CSV builders escape formulas end-to-end",
            ok4,
            f"p6_state={p6_parsed.loc[0, 'State']}, p6_val={p6_parsed.loc[0, 'Predicted Value']}",
        )
    except Exception:
        record("4. SEC-MED-02: p6/p7 CSV export builders", False, traceback.format_exc())

    # ── TEST 5: DEP-MED-01 Bounded Dependencies, Runtime/Dev Constraints & pip check ─
    try:
        def _read_req_entries(path: pathlib.Path) -> tuple[list[str], list[str]]:
            refs, pkgs = [], []
            for ln in path.read_text(encoding="utf-8").splitlines():
                s = ln.strip()
                if not s or s.startswith("#"):
                    continue
                if s.startswith(("-r ", "-c ")):
                    refs.append(s)
                else:
                    pkgs.append(s)
            return refs, pkgs

        _, req_lines = _read_req_entries(pathlib.Path(ROOT_DIR, "requirements.txt"))
        _, cons_lines = _read_req_entries(pathlib.Path(ROOT_DIR, "constraints.txt"))
        dev_req_path = pathlib.Path(ROOT_DIR, "requirements-dev.txt")
        dev_cons_path = pathlib.Path(ROOT_DIR, "constraints-dev.txt")
        dev_exists = dev_req_path.exists() and dev_cons_path.exists()

        # 5A. Runtime requirements & runtime constraints (strictly required installed)
        unbounded: list[str] = []
        incompatible: list[str] = []
        req_names: set[str] = set()
        cons_names: set[str] = set()

        for raw in req_lines:
            req = Requirement(raw)
            req_names.add(req.name.lower())
            ops = {s.operator for s in req.specifier}
            if not (">=" in ops and "<" in ops):
                unbounded.append(raw)
            installed_ver = Version(importlib_meta.version(req.name))
            if installed_ver not in req.specifier:
                incompatible.append(f"{req.name}=={installed_ver} not in {req.specifier}")

        for raw in cons_lines:
            req = Requirement(raw)
            cons_names.add(req.name.lower())
            installed_ver = Version(importlib_meta.version(req.name))
            if installed_ver not in req.specifier:
                incompatible.append(f"runtime constraint {raw} != {installed_ver}")

        runtime_set_matches = (req_names == cons_names)

        # 5B. Development/training dependencies & constraints (separate; optional at runtime)
        dev_refs, dev_lines = _read_req_entries(dev_req_path)
        dev_cons_refs, dev_cons_lines = _read_req_entries(dev_cons_path)
        dev_refs_ok = ("-r requirements.txt" in dev_refs) and ("-c constraints.txt" in dev_cons_refs)

        dev_checked: list[str] = []
        dev_absent: list[str] = []
        for raw in dev_lines:
            req = Requirement(raw)
            ops = {s.operator for s in req.specifier}
            if not (">=" in ops and "<" in ops):
                unbounded.append(f"dev:{raw}")
            try:
                installed_ver = Version(importlib_meta.version(req.name))
                if installed_ver not in req.specifier:
                    incompatible.append(f"dev {req.name}=={installed_ver} not in {req.specifier}")
                dev_checked.append(f"{req.name}=={installed_ver}")
            except importlib_meta.PackageNotFoundError:
                dev_absent.append(req.name)

        for raw in dev_cons_lines:
            req = Requirement(raw)
            try:
                installed_ver = Version(importlib_meta.version(req.name))
                if installed_ver not in req.specifier:
                    incompatible.append(f"dev constraint {raw} != {installed_ver}")
            except importlib_meta.PackageNotFoundError:
                pass

        pip_chk = subprocess.run([sys.executable, "-m", "pip", "check"], capture_output=True, text=True)
        ok5 = (
            (len(req_lines) == 9)
            and runtime_set_matches
            and dev_exists
            and dev_refs_ok
            and (not unbounded)
            and (not incompatible)
            and (pip_chk.returncode == 0)
        )
        record(
            "5. DEP-MED-01: Bounded requirements.txt, runtime/dev constraints & pip check",
            ok5,
            f"runtime_reqs={len(req_lines)}, set_match={runtime_set_matches}, dev_present={dev_checked}, dev_absent={dev_absent}, incompatible={incompatible}, pip_check={pip_chk.returncode}",
        )
    except Exception:
        record("5. DEP-MED-01: Dependency bounds & pip check", False, traceback.format_exc())

    # ── TEST 6: DEP-MED-02 Zero Deprecated use_container_width Remaining ─────
    try:
        runtime_files = (
            [pathlib.Path(ROOT_DIR, "app.py")]
            + sorted(pathlib.Path(ROOT_DIR, "pages").glob("*.py"))
            + sorted(pathlib.Path(ROOT_DIR, "services").glob("*.py"))
            + sorted(pathlib.Path(ROOT_DIR, "components").glob("*.py"))
            + sorted(pathlib.Path(ROOT_DIR, "utils").glob("*.py"))
        )
        leftover: list[str] = []
        width_stretch_count = 0
        for fp in runtime_files:
            txt = fp.read_text(encoding="utf-8")
            if "use_container_width" in txt:
                leftover.append(fp.name)
            width_stretch_count += txt.count('width="stretch"')

        ok6 = (not leftover) and (width_stretch_count == 50)
        record(
            "6. DEP-MED-02: Zero remaining use_container_width (50 migrated to width='stretch')",
            ok6,
            f"leftover={leftover}, width_stretch_count={width_stretch_count}",
        )
    except Exception:
        record("6. DEP-MED-02: use_container_width scan", False, traceback.format_exc())

    passed_cnt = sum(1 for _, ok, _ in RESULTS if ok)
    total_cnt = len(RESULTS)
    failed_cnt = total_cnt - passed_cnt
    print("\n" + "=" * 80)
    print(f"PHASE 5 STEP 3 TEST SUMMARY: {passed_cnt}/{total_cnt} PASSED, {failed_cnt} FAILED")
    print("=" * 80)
    return 0 if failed_cnt == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
