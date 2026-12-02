import os
import sys
import re
import time
import pathlib
import tempfile
import datetime
import traceback

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
os.environ["FARMSATHI_TEST_MODE"] = "1"

import pandas as pd
from streamlit.testing.v1 import AppTest
from services import market_service as ms


def run_tests():
    print("=" * 80)
    print("FARMSATHI PRO: PHASE 4 STEP 4.3E — MARKET INSIGHTS INTEGRATION TESTS")
    print("=" * 80)

    results = []

    def record(name, ok, detail=""):
        status = "PASS" if ok else "FAIL"
        results.append((name, status, detail))
        print(f"  [{status}] {name} -> {detail}")

    # ── TEST 0: Static Audit ──────────────────────────────────────
    try:
        src = pathlib.Path("pages/p4_market.py").read_text(encoding="utf-8")
        forbidden = [
            "sample_data", "demo_banner", "get_monthly_price_data",
            "get_market_arrivals_data", "get_crop_price_comparison",
            "14,850 Quintals", "mandi_prices_all_years",
        ]
        found = [tok for tok in forbidden if tok in src]
        record("0. Static audit: zero sample_data, fake arrivals, or demo helpers remain", len(found) == 0, f"forbidden={found}")
    except Exception:
        record("0. Static audit", False, traceback.format_exc())

    # ── TEST 1: Dataset Loading, Caching & Invalidation ───────────
    try:
        t0 = time.time()
        df_loaded = ms.load_market_dataset()
        t_first = time.time() - t0
        t1 = time.time()
        df_cached = ms.load_market_dataset()
        t_second = time.time() - t1

        ms.invalidate_market_cache()
        df_reloaded = ms.load_market_dataset()

        ok1 = (
            len(df_loaded) == 3157735
            and df_loaded is df_cached
            and t_second < 0.05
            and len(df_reloaded) == 3157735
            and "Market_Norm" in df_loaded.columns
            and "Season" in df_loaded.columns
        )
        record("1. Dataset loading, precomputed columns, caching & cache invalidation", ok1,
               f"rows={len(df_loaded)}, cold={t_first:.2f}s, cached={t_second:.5f}s")
    except Exception:
        record("1. Dataset loading & caching", False, traceback.format_exc())

    # ── TEST 2: Filter Metadata Accuracy ──────────────────────────
    try:
        meta = ms.get_market_filter_metadata()
        ok2 = (
            len(meta["commodities"]) == 9
            and meta["commodities"] == ["Rice", "Wheat", "Maize", "Cotton", "Soyabean", "Arhar/Tur", "Potato", "Onion", "Tomato"]
            and len(meta["states"]) == 33
            and meta["years"] == [2015, 2020, 2025, 2026]
            and meta["date_min"] == datetime.date(2015, 1, 1)
            and meta["date_max"] == datetime.date(2026, 4, 20)
            and 2026 in meta["partial_years"]
        )
        record("2. Filter metadata accuracy (9 crops, 33 states, exact date bounds)", ok2,
               f"crops=9, states={len(meta['states'])}, range={meta['date_min']}..{meta['date_max']}")
    except Exception:
        record("2. Filter metadata", False, traceback.format_exc())

    # ── TEST 3, 4, 5, 9: Filters, Cascading All, KPI Parity & APMC Normalization ─
    try:
        # Query Onion in Nashik, Maharashtra, Lasalgaon across all years (unifies 2015/2020/2025 'Lasalgaon' + 2026 'Lasalgaon APMC')
        ins_las = ms.query_market_insights(
            state="Maharashtra",
            district="Nashik",
            market="Lasalgaon APMC", # passed with APMC suffix -> normalizes to Lasalgaon!
            commodity="Onion",
            start_date=datetime.date(2015, 1, 1),
            end_date=datetime.date(2026, 4, 20),
        )

        # Direct Parquet calculation for verification
        raw_df = pd.read_parquet(
            ms.DEFAULT_SELECTED_CROPS_PARQUET,
            columns=["State", "District", "Market", "Commodity", "Arrival_Date", "Modal_Price"],
        )
        raw_mask = (
            (raw_df["State"] == "Maharashtra")
            & (raw_df["District"] == "Nashik")
            & (raw_df["Market"].isin(["Lasalgaon", "Lasalgaon APMC"]))
            & (raw_df["Commodity"] == "Onion")
        )
        raw_slice = raw_df.loc[raw_mask]

        k = ins_las["kpis"]
        ok_parity = (
            ins_las["has_data"] is True
            and k["record_count"] == len(raw_slice)
            and k["distinct_markets"] == 1
            and abs(k["avg_modal_price"] - round(float(raw_slice["Modal_Price"].mean()), 2)) < 0.02
            and abs(k["median_modal_price"] - round(float(raw_slice["Modal_Price"].median()), 2)) < 0.02
            and abs(k["min_modal_price"] - round(float(raw_slice["Modal_Price"].min()), 2)) < 0.02
            and abs(k["max_modal_price"] - round(float(raw_slice["Modal_Price"].max()), 2)) < 0.02
            and k["includes_partial_2026"] is True
        )
        record("3,5,9. Cascading filter, APMC normalization & exact KPI parity vs Parquet", ok_parity,
               f"Lasalgaon records={k['record_count']}=={len(raw_slice)}, avg=Rs.{k['avg_modal_price']}, distinct_mkts={k['distinct_markets']}")

        # Test Cascading "All" options: All States + All Districts + All Mandis for Wheat in 2026
        ins_all = ms.query_market_insights(
            state="All States",
            district="All Districts",
            market="All Mandis",
            commodity="Wheat",
            start_date=datetime.date(2026, 1, 1),
            end_date=datetime.date(2026, 4, 20),
        )
        raw_wheat_2026 = raw_df[
            (raw_df["Commodity"] == "Wheat")
            & (pd.to_datetime(raw_df["Arrival_Date"]).dt.year == 2026)
        ]
        # Also verify Rice across all observed years (2015-2026; Rice exists in 2015, 2020, 2025)
        ins_rice_all = ms.query_market_insights(
            state="All States",
            district="All Districts",
            market="All Mandis",
            commodity="Rice",
            start_date=datetime.date(2015, 1, 1),
            end_date=datetime.date(2026, 4, 20),
        )
        raw_rice_all = raw_df[raw_df["Commodity"] == "Paddy (Dhan)(Common)"]
        ok_all = (
            ins_all["has_data"] is True
            and ins_all["kpis"]["record_count"] == len(raw_wheat_2026)
            and ins_all["kpis"]["distinct_markets"] > 100
            and ins_rice_all["has_data"] is True
            and ins_rice_all["kpis"]["record_count"] == len(raw_rice_all)
        )
        record("4. Cascading 'All' options parity (2026 Wheat & All-Years Rice across All States)", ok_all,
               f"wheat_2026={ins_all['kpis']['record_count']}=={len(raw_wheat_2026)} (mkts={ins_all['kpis']['distinct_markets']}), rice_all={ins_rice_all['kpis']['record_count']}=={len(raw_rice_all)}")
    except Exception:
        record("3-5,9. Filters & KPI parity", False, traceback.format_exc())

    # ── TEST 6: Chart Data Accuracy (No Gap Zero-Fill, Partial 2026, 9 Crops) ─
    try:
        # Check multi-year trend periods exclude gap years 2016-2019 & 2021-2024
        trend_periods = ins_las["price_trends_df"]["Period"].tolist()
        gap_years = {"2016", "2017", "2018", "2019", "2021", "2022", "2023", "2024"}
        has_gap_years = any(p[:4] in gap_years for p in trend_periods)
        no_zero_prices = (ins_las["price_trends_df"]["Min_Modal_Price"] > 0).all()

        # Check 2026 Wheat partial year only contains Q1 & Q2 (Apr 1-20) and 8 crops in 2026
        quarters_2026 = set(ins_all["quarterly_df"]["Quarter"].tolist())
        crops_2026_count = len(ins_all["crop_comparison_df"])
        # Check All-Years (2015-2026) crop comparison contains all 9 approved commodities
        crops_all_count = len(ins_rice_all["crop_comparison_df"])
        has_no_quintal_col = "Arrivals" not in ins_all["reporting_frequency_df"].columns

        ok6 = (
            (not has_gap_years)
            and no_zero_prices
            and (quarters_2026 <= {"Q1", "Q2"})
            and (crops_2026_count == 8)
            and (crops_all_count == 9)
            and has_no_quintal_col
        )
        record("6. Chart data accuracy (no gap zero-fill, partial 2026 quarters, 8 in 2026 / 9 all-years)", ok6,
               f"gap_years={has_gap_years}, q2026={sorted(quarters_2026)}, crops_2026={crops_2026_count}, crops_all={crops_all_count}")
    except Exception:
        record("6. Chart accuracy", False, traceback.format_exc())

    # ── TEST 7: Empty-Filter Results (Service + UI AppTest) ───────
    try:
        # Query gap year 2022 -> must return has_data=False cleanly
        ins_gap = ms.query_market_insights(
            state="Maharashtra",
            district="Nashik",
            market="Lasalgaon",
            commodity="Onion",
            start_date=datetime.date(2022, 1, 1),
            end_date=datetime.date(2022, 12, 31),
        )
        def run_market_ui():
            import pages.p4_market as mpage
            mpage.render()

        at_m = AppTest.from_function(run_market_ui, default_timeout=30).run()
        assert not at_m.exception, f"Initial market UI exception: {at_m.exception}"

        # Select Custom Date Range and enter 2022-01-01 to 2022-12-31
        at_m.selectbox(key="mi_year_preset").select("Custom Date Range").run()
        at_m.date_input(key="mi_start").set_value(datetime.date(2022, 1, 1)).run()
        at_m.date_input(key="mi_end").set_value(datetime.date(2022, 12, 31)).run()
        assert not at_m.exception
        warn_msgs = [w.value for w in at_m.warning]
        empty_ui_ok = any("No Historical Records Found" in w for w in warn_msgs)
        record("7. Empty-filter results handled cleanly in service & UI", (not ins_gap["has_data"]) and empty_ui_ok,
               f"gap_has_data={ins_gap['has_data']}, ui_warn={empty_ui_ok}")
    except Exception:
        record("7. Empty filter handling", False, traceback.format_exc())

    # ── TEST 8: Missing & Corrupted Parquet Handling ──────────────
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            def run_market_ui():
                import pages.p4_market as mpage
                mpage.render()

            # Missing parquet
            at_miss = AppTest.from_function(run_market_ui, default_timeout=30)
            at_miss.session_state["_market_parquet_path"] = os.path.join(tmpdir, "missing.parquet")
            at_miss.run()
            miss_ok = (not at_miss.exception) and any("Market Dataset Error" in e.value for e in at_miss.error)

            # Corrupted parquet
            bad_pq = os.path.join(tmpdir, "corrupt_market.parquet")
            with open(bad_pq, "w", encoding="utf-8") as f:
                f.write("CORRUPT PARQUET")
            at_cor = AppTest.from_function(run_market_ui, default_timeout=30)
            at_cor.session_state["_market_parquet_path"] = bad_pq
            at_cor.run()
            cor_ok = (not at_cor.exception) and any("Market Dataset Error" in e.value for e in at_cor.error)

            record("8. Missing & corrupted Parquet handled safely with st.error", miss_ok and cor_ok,
                   f"missing={miss_ok}, corrupt={cor_ok}")
    except Exception:
        record("8. Missing/corrupt parquet", False, traceback.format_exc())

    # ── TEST 10: Full Application Navigation ──────────────────────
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
        record("10. Full application navigation across all 8 sidebar routes", nav_ok, f"routes_verified={len(nav_keys)}")
    except Exception:
        record("10. Full app navigation", False, traceback.format_exc())

    passed = sum(1 for r in results if r[1] == "PASS")
    failed = sum(1 for r in results if r[1] == "FAIL")
    print("\n" + "=" * 80)
    print(f"PHASE 4 STEP 4.3E TEST SUMMARY: {passed}/{len(results)} PASSED, {failed} FAILED")
    print("=" * 80)


if __name__ == "__main__":
    run_tests()
