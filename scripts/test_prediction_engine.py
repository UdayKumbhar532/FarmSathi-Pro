import os
import sys
import json
import traceback

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from services.prediction_engine import (
    validate_artifacts_exist,
    load_yield_model,
    load_price_model,
    load_yield_encoders,
    load_price_encoders,
    predict_crop_yield,
    predict_crop_price,
    normalize_apmc_name,
    YIELD_FEATURE_COLS,
    PRICE_FEATURE_COLS
)

def run_tests():
    print("="*80)
    print("FARMSATHI PRO: TESTING PREDICTION ENGINE (PHASE 4 STEP 2)")
    print("="*80)

    test_results = {
        "tests_passed": 0,
        "tests_failed": 0,
        "test_details": []
    }

    def record_test(name, passed, details):
        if passed:
            test_results["tests_passed"] += 1
            print(f"  [PASS] {name}")
        else:
            test_results["tests_failed"] += 1
            print(f"  [FAIL] {name}: {details}")
        test_results["test_details"].append({
            "test_name": name,
            "status": "PASS" if passed else "FAIL",
            "details": details
        })

    # TEST 1: ARTIFACT EXISTENCE
    print("\n--- Test 1: Artifact Existence Validation ---")
    try:
        artifacts = validate_artifacts_exist()
        all_exist = all(artifacts.values())
        record_test("All required Phase 3 model artifacts and tables exist on disk", all_exist, artifacts)
    except Exception as e:
        record_test("All required Phase 3 model artifacts and tables exist on disk", False, str(e))

    # TEST 2: MODEL LOADING & CACHING
    print("\n--- Test 2: Model Loading ---")
    try:
        y_model = load_yield_model()
        p_model = load_price_model()
        is_xgb = "XGBRegressor" in str(type(y_model))
        is_lgbm = "LGBMRegressor" in str(type(p_model))
        record_test("Yield model is XGBoost Regressor", is_xgb, str(type(y_model)))
        record_test("Price model is LightGBM Regressor", is_lgbm, str(type(p_model)))
    except Exception as e:
        record_test("Model loading", False, str(e))

    # TEST 3: FEATURE NAMES & ORDERING PARITY
    print("\n--- Test 3: Feature Schema and Ordering Parity ---")
    try:
        y_model_features = list(y_model.feature_names_in_)
        p_model_features = list(p_model.feature_names_in_)

        yield_match = (y_model_features == YIELD_FEATURE_COLS)
        price_match = (p_model_features == PRICE_FEATURE_COLS)

        record_test("Crop Yield feature names and order match XGBoost training schema exactly", yield_match, {
            "expected_count": len(YIELD_FEATURE_COLS),
            "actual_count": len(y_model_features),
            "match": yield_match
        })
        record_test("Crop Price feature names and order match LightGBM training schema exactly", price_match, {
            "expected_count": len(PRICE_FEATURE_COLS),
            "actual_count": len(p_model_features),
            "match": price_match
        })
    except Exception as e:
        record_test("Feature schema parity", False, str(e))

    # TEST 4: CROP YIELD PREDICTION & AREA MAPPING
    print("\n--- Test 4: Crop Yield Prediction & Farm Area Separation ---")
    try:
        # Standard Rice in Telangana, Warangal, 3.5 ha
        res_yield = predict_crop_yield(
            crop="Rice",
            state="Telangana",
            district="Warangal",
            season="Kharif",
            user_farm_area_ha=3.5,
            crop_year=2024
        )
        has_yield = res_yield["predicted_yield_mt_ha"] > 0
        has_prod = res_yield["total_farm_production_mt"] == round(res_yield["predicted_yield_mt_ha"] * 3.5, 2)
        has_area_audit = "district_acreage_used_ha" in res_yield["area_mapping"]

        record_test("Crop Yield prediction produces positive yield in MT/ha", has_yield, f"{res_yield['predicted_yield_mt_ha']} MT/ha")
        record_test("Total production correctly multiplies yield by user's farm area", has_prod, f"{res_yield['total_farm_production_mt']} MT")
        record_test("District macro-acreage is separated from farmer plot size", has_area_audit, res_yield["area_mapping"])
        print(f"    -> Predicted Yield: {res_yield['predicted_yield_mt_ha']} MT/ha | Farm Production: {res_yield['total_farm_production_mt']} MT (Farm: 3.5 ha, District Acreage: {res_yield['area_mapping']['district_acreage_used_ha']} ha)")
    except Exception as e:
        record_test("Crop Yield prediction", False, traceback.format_exc())

    # TEST 5: YIELD INVALID INPUT HANDLING
    print("\n--- Test 5: Crop Yield Error Handling ---")
    try:
        # Invalid area (<=0)
        try:
            predict_crop_yield(crop="Rice", state="Telangana", district="Warangal", season="Kharif", user_farm_area_ha=0.0)
            record_test("Zero/negative farm area raises ValueError", False, "No exception raised")
        except ValueError as ve:
            record_test("Zero/negative farm area raises ValueError", True, str(ve))

        # Unsupported crop (e.g. Banana)
        try:
            predict_crop_yield(crop="Banana", state="Telangana", district="Warangal", season="Kharif", user_farm_area_ha=2.5)
            record_test("Unsupported crop raises informative ValueError", False, "No exception raised")
        except ValueError as ve:
            record_test("Unsupported crop raises informative ValueError", True, str(ve))
    except Exception as e:
        record_test("Yield error handling", False, str(e))

    # TEST 6: APMC MARKET NORMALIZATION & ENCODING
    print("\n--- Test 6: APMC Normalization & Market Matching ---")
    try:
        norm_test1 = normalize_apmc_name("Khargone APMC") == "Khargone"
        norm_test2 = normalize_apmc_name("Chandausi   apmc  ") == "Chandausi"
        norm_test3 = normalize_apmc_name("Lasalgaon Mandi") == "Lasalgaon Mandi"
        record_test("normalize_apmc_name strips case-insensitive APMC and whitespace", norm_test1 and norm_test2 and norm_test3, {
            "Khargone APMC": normalize_apmc_name("Khargone APMC"),
            "Chandausi   apmc  ": normalize_apmc_name("Chandausi   apmc  ")
        })

        # Test price prediction with normalized APMC
        res_price_norm = predict_crop_price(
            commodity="Onion",
            state="Maharashtra",
            district="Nashik",
            market="Lasalgaon APMC",
            recent_modal_price=2200.0,
            arrival_date="2026-04-15"
        )
        record_test("Predict price with 'Lasalgaon APMC' correctly resolves via normalization", res_price_norm["predicted_modal_price_rs_qtl"] > 0, {
            "predicted_modal_price": res_price_norm["predicted_modal_price_rs_qtl"],
            "market_normalized": res_price_norm["market_normalized"],
            "is_known_market": res_price_norm["is_known_market"]
        })
        print(f"    -> Predicted Modal Price: Rs. {res_price_norm['predicted_modal_price_rs_qtl']}/Qtl (Market: {res_price_norm['market']} -> Norm: {res_price_norm['market_normalized']}, Known: {res_price_norm['is_known_market']})")
    except Exception as e:
        record_test("APMC Normalization test", False, traceback.format_exc())

    # TEST 7: MISSING PRICE LAG & FALLBACK HANDLING
    print("\n--- Test 7: Missing Price Features & Training Fallback Lookup ---")
    try:
        # Case A: User benchmark provided
        res_user_lag = predict_crop_price(
            commodity="Wheat",
            state="Madhya Pradesh",
            district="Indore",
            market="Indore",
            recent_modal_price=2450.0,
            arrival_date="2026-03-20"
        )
        record_test("Price prediction with user benchmark sets has_lag_1=True", res_price_norm["lag_feature_handling"]["has_lag_1"] is True, res_user_lag["lag_feature_handling"])

        # Case B: Cold-start / No user benchmark -> Query training fallback
        res_cold_start = predict_crop_price(
            commodity="Wheat",
            state="Madhya Pradesh",
            district="Indore",
            market="Indore",
            recent_modal_price=None, # Missing lag!
            arrival_date="2026-03-20"
        )
        fb_available = res_cold_start["lag_feature_handling"]["fallback_available"]
        fb_val = res_cold_start["lag_feature_handling"]["fallback_median_price_rs_qtl"]
        has_pred = res_cold_start["predicted_modal_price_rs_qtl"] > 0
        lag_is_none = res_cold_start["feature_vector"]["Lag_1_Price"] is None

        record_test("Cold-start correctly passes native NaN to LightGBM", lag_is_none, "Lag_1_Price is None/NaN in feature vector")
        record_test("Cold-start successfully queries training District-Season-Commodity fallback", fb_available, f"Fallback Median: Rs. {fb_val}/Qtl")
        record_test("LightGBM successfully predicts price on cold-start with native NaNs", has_pred, f"Rs. {res_cold_start['predicted_modal_price_rs_qtl']}/Qtl")
        print(f"    -> Cold-Start Prediction: Rs. {res_cold_start['predicted_modal_price_rs_qtl']}/Qtl | Fallback Table Median: Rs. {fb_val}/Qtl (Obs: {res_cold_start['lag_feature_handling']['fallback_training_observations']})")
    except Exception as e:
        record_test("Missing price features test", False, traceback.format_exc())

    # TEST 8: UNKNOWN MARKET SAFE GENERALIZATION
    print("\n--- Test 8: Unknown Market Name Handling ---")
    try:
        res_unseen = predict_crop_price(
            commodity="Potato",
            state="Uttar Pradesh",
            district="Agra",
            market="Totally_Unknown_New_Fictional_Mandi_2026",
            recent_modal_price=1200.0,
            arrival_date="2026-02-10"
        )
        is_unknown = (res_unseen["is_known_market"] is False)
        code_is_neg1 = (res_unseen["feature_vector"]["Market_Code"] == -1)
        has_safe_pred = res_unseen["predicted_modal_price_rs_qtl"] > 0

        record_test("Unknown market is safely assigned Market_Code = -1 without error", code_is_neg1, f"Market_Code = {res_unseen['feature_vector']['Market_Code']}")
        record_test("LightGBM generalizes safely on unknown market via regional/commodity features", has_safe_pred, f"Predicted: Rs. {res_unseen['predicted_modal_price_rs_qtl']}/Qtl")
        print(f"    -> Unseen Market Prediction: Rs. {res_unseen['predicted_modal_price_rs_qtl']}/Qtl (Market_Code: {res_unseen['feature_vector']['Market_Code']})")
    except Exception as e:
        record_test("Unknown market handling", False, traceback.format_exc())

    # TEST 9: PRICE INVALID COMMODITY ERROR HANDLING
    print("\n--- Test 9: Price Invalid Commodity Error Handling ---")
    try:
        try:
            predict_crop_price(commodity="Coffee", state="Karnataka", district="Mysore", market="Mysore")
            record_test("Unsupported commodity raises informative ValueError", False, "No exception raised")
        except ValueError as ve:
            record_test("Unsupported commodity raises informative ValueError", True, str(ve))
    except Exception as e:
        record_test("Price error handling", False, str(e))

    print("\n" + "="*80)
    print(f"TEST SUMMARY: {test_results['tests_passed']} PASSED, {test_results['tests_failed']} FAILED")
    print("="*80)
    return test_results

if __name__ == '__main__':
    results = run_tests()
    with open('ml_training/results/temp_engine_test.json', 'w') as f:
        json.dump(results, f, indent=2)
