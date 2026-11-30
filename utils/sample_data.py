"""
FarmSathi Pro – Sample / Demo Data
====================================
All data in this file is for FRONTEND DEMONSTRATION ONLY.
Replace with real datasets during Phase 2 backend integration.
"""
from __future__ import annotations
import pandas as pd
import numpy as np

# ──────────────────────────────────────────────
# CONSTANTS  (dropdowns)
# ──────────────────────────────────────────────

CROPS = [
    "Rice", "Wheat", "Cotton", "Maize", "Tomato", "Onion",
    "Chilli", "Groundnut", "Sugarcane", "Soybean", "Bajra",
    "Jowar", "Mustard", "Potato", "Banana",
]

SEASONS = ["Kharif", "Rabi", "Zaid", "Whole Year"]

STATES = [
    "Andhra Pradesh", "Bihar", "Gujarat", "Haryana",
    "Karnataka", "Madhya Pradesh", "Maharashtra",
    "Punjab", "Rajasthan", "Tamil Nadu", "Telangana",
    "Uttar Pradesh", "West Bengal",
]

DISTRICTS: dict[str, list[str]] = {
    "Andhra Pradesh":  ["Guntur", "Krishna", "Kurnool", "Nellore", "West Godavari"],
    "Bihar":           ["Patna", "Gaya", "Muzaffarpur", "Bhagalpur", "Darbhanga"],
    "Gujarat":         ["Ahmedabad", "Surat", "Rajkot", "Anand", "Kutch"],
    "Haryana":         ["Ambala", "Hisar", "Karnal", "Rohtak", "Sirsa"],
    "Karnataka":       ["Bangalore Rural", "Mysore", "Dharwad", "Haveri", "Raichur"],
    "Madhya Pradesh":  ["Indore", "Bhopal", "Jabalpur", "Gwalior", "Ujjain"],
    "Maharashtra":     ["Pune", "Nashik", "Aurangabad", "Nagpur", "Solapur"],
    "Punjab":          ["Amritsar", "Ludhiana", "Patiala", "Jalandhar", "Firozpur"],
    "Rajasthan":       ["Jaipur", "Jodhpur", "Bikaner", "Ajmer", "Kota"],
    "Tamil Nadu":      ["Coimbatore", "Madurai", "Salem", "Tiruchirappalli", "Tirunelveli"],
    "Telangana":       ["Hyderabad", "Warangal", "Nizamabad", "Karimnagar", "Nalgonda"],
    "Uttar Pradesh":   ["Lucknow", "Agra", "Kanpur", "Varanasi", "Meerut"],
    "West Bengal":     ["Kolkata", "Howrah", "Murshidabad", "Bardhaman", "Nadia"],
}

MARKETS: dict[str, list[str]] = {
    "Andhra Pradesh":  ["Guntur Mandi", "Kurnool Mandi", "Vijayawada Mandi"],
    "Gujarat":         ["Unjha APMC", "Rajkot APMC", "Ahmedabad APMC"],
    "Haryana":         ["Karnal Mandi", "Hisar Mandi", "Ambala Mandi"],
    "Karnataka":       ["APMC Mysore", "APMC Dharwad", "APMC Hubli"],
    "Madhya Pradesh":  ["Indore Mandi", "Bhopal Mandi", "Jabalpur Mandi"],
    "Maharashtra":     ["Lasalgaon Mandi", "Pune APMC", "Nashik APMC"],
    "Punjab":          ["Ludhiana Mandi", "Amritsar Mandi", "Patiala Mandi"],
    "Telangana":       ["Warangal Mandi", "Nizamabad Mandi", "Karimnagar Mandi"],
    "Uttar Pradesh":   ["Azadpur Mandi", "Agra Mandi", "Kanpur Mandi"],
    "West Bengal":     ["Kolkata Market", "Howrah Mandi", "Bardhaman Mandi"],
}

SOIL_TYPES      = ["Alluvial", "Black (Regur)", "Red & Laterite", "Sandy Loam", "Clay", "Loam"]
IRRIGATION_TYPES = ["Canal Irrigation", "Tube Well / Bore Well", "Drip / Sprinkler", "Rainfed Only", "Tank / Pond"]

# ──────────────────────────────────────────────
# DASHBOARD STATS  (demo)
# ──────────────────────────────────────────────

DASHBOARD_STATS = {
    "total_crops":          15,
    "agricultural_markets": 48,
    "yield_predictions":    324,
    "price_predictions":    512,
}

# ──────────────────────────────────────────────
# CROP PRODUCTION  (demo kg / hectare)
# ──────────────────────────────────────────────

def get_crop_production_data() -> pd.DataFrame:
    np.random.seed(42)
    return pd.DataFrame({
        "Crop":       CROPS[:10],
        "Production_MT": [
            104_800, 97_350, 62_500, 55_200, 48_000,
            39_700,  31_200, 28_900, 70_000, 45_000,
        ],
        "Area_Ha": [
            44_200, 39_800, 28_000, 24_000, 18_500,
            16_200, 12_800, 15_600, 20_000, 19_000,
        ],
    }).assign(Yield_T_Ha=lambda d: (d.Production_MT / d.Area_Ha).round(2))

# ──────────────────────────────────────────────
# MONTHLY PRICE TRENDS  (demo ₹/quintal)
# ──────────────────────────────────────────────

def get_monthly_price_data(crop: str = "Wheat") -> pd.DataFrame:
    np.random.seed(hash(crop) % 100)
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
              "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    base_prices: dict[str, int] = {
        "Rice": 2000, "Wheat": 2200, "Cotton": 7000, "Maize": 1700,
        "Tomato": 1500, "Onion": 1800, "Chilli": 9000, "Groundnut": 5500,
    }
    base = base_prices.get(crop, 2000)
    prices = base + np.random.randint(-300, 400, 12)
    return pd.DataFrame({
        "Month":       months,
        "Min_Price":   (prices * 0.88).astype(int),
        "Modal_Price": prices.astype(int),
        "Max_Price":   (prices * 1.12).astype(int),
    })

# ──────────────────────────────────────────────
# MARKET ARRIVALS  (demo quintals)
# ──────────────────────────────────────────────

def get_market_arrivals_data() -> pd.DataFrame:
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
              "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    np.random.seed(7)
    return pd.DataFrame({
        "Month":    months,
        "Arrivals": np.random.randint(1500, 9000, 12),
    })

# ──────────────────────────────────────────────
# CROP-WISE PRICE COMPARISON
# ──────────────────────────────────────────────

def get_crop_price_comparison() -> pd.DataFrame:
    return pd.DataFrame({
        "Crop":        ["Rice", "Wheat", "Cotton", "Maize", "Tomato", "Onion", "Chilli", "Groundnut"],
        "Modal_Price": [2050,   2300,    7200,    1750,    1600,     1900,    9200,     5700],
        "Min_Price":   [1800,   2000,    6500,    1500,    900,      1200,    7500,     5000],
        "Max_Price":   [2300,   2600,    8000,    2000,    2500,     2700,    11000,    6400],
    })

# ──────────────────────────────────────────────
# YIELD COMPARISON  (demo t/ha)
# ──────────────────────────────────────────────

def get_yield_comparison() -> pd.DataFrame:
    return pd.DataFrame({
        "Crop":       ["Rice", "Wheat", "Cotton", "Maize", "Groundnut", "Soybean", "Mustard", "Bajra"],
        "Yield_T_Ha": [2.37,   3.26,    0.56,    2.98,    1.72,        1.14,      1.38,      1.10],
        "Target":     [3.00,   4.00,    0.70,    3.50,    2.00,        1.50,      1.80,      1.40],
    })

# ──────────────────────────────────────────────
# 7-DAY PRICE FORECAST  (demo)
# ──────────────────────────────────────────────

def get_price_forecast(base_price: int = 2200) -> pd.DataFrame:
    import datetime
    np.random.seed(55)
    today = datetime.date.today()
    dates = [today + datetime.timedelta(days=i) for i in range(7)]
    changes = np.cumsum(np.random.randint(-80, 90, 7))
    prices  = base_price + changes
    return pd.DataFrame({
        "Date":  [d.strftime("%d %b") for d in dates],
        "Price": prices.tolist(),
    })

# ──────────────────────────────────────────────
# MODEL METRICS  (demo – placeholder values)
# ──────────────────────────────────────────────

YIELD_MODEL_METRICS = {
    "Linear Regression":       {"MAE": 0.52, "RMSE": 0.68, "R2": 0.71},
    "Decision Tree":           {"MAE": 0.44, "RMSE": 0.60, "R2": 0.76},
    "Random Forest":           {"MAE": 0.31, "RMSE": 0.42, "R2": 0.88},
    "XGBoost":                 {"MAE": 0.28, "RMSE": 0.38, "R2": 0.91},
}

PRICE_MODEL_METRICS = {
    "Linear Regression":       {"MAE": 148.2, "RMSE": 198.6, "R2": 0.69},
    "Decision Tree":           {"MAE": 125.4, "RMSE": 170.3, "R2": 0.74},
    "Random Forest":           {"MAE": 98.7,  "RMSE": 132.1, "R2": 0.83},
    "XGBoost":                 {"MAE": 85.3,  "RMSE": 115.8, "R2": 0.87},
}

def get_model_metrics_df(metrics: dict) -> pd.DataFrame:
    rows = []
    for model, m in metrics.items():
        rows.append({"Model": model, "MAE": m["MAE"], "RMSE": m["RMSE"], "R²": m["R2"]})
    return pd.DataFrame(rows)

def get_actual_vs_predicted(seed: int = 42, task: str = "yield") -> pd.DataFrame:
    np.random.seed(seed)
    n = 60
    actual = np.random.uniform(0.5, 5.0, n) if task == "yield" else np.random.uniform(1000, 10000, n)
    noise  = np.random.normal(0, 0.15 * actual.mean(), n)
    return pd.DataFrame({"Actual": actual.round(2), "Predicted": (actual + noise).round(2)})

# ──────────────────────────────────────────────
# PREDICTION HISTORY  (demo records)
# ──────────────────────────────────────────────

def get_prediction_history() -> pd.DataFrame:
    import datetime
    records = [
        {"ID": "PH-001", "Type": "Yield",  "Crop": "Rice",      "Location": "Guntur, AP",         "Result": "3.42 t/ha",     "Date": "2026-11-28", "Status": "Completed"},
        {"ID": "PH-002", "Type": "Price",  "Crop": "Wheat",     "Location": "Karnal, Haryana",     "Result": "₹2,350/qtl",    "Date": "2026-11-27", "Status": "Completed"},
        {"ID": "PH-003", "Type": "Yield",  "Crop": "Cotton",    "Location": "Nagpur, MH",          "Result": "0.62 t/ha",     "Date": "2026-11-26", "Status": "Completed"},
        {"ID": "PH-004", "Type": "Price",  "Crop": "Tomato",    "Location": "Lasalgaon, MH",       "Result": "₹1,820/qtl",    "Date": "2026-11-25", "Status": "Completed"},
        {"ID": "PH-005", "Type": "Yield",  "Crop": "Maize",     "Location": "Ludhiana, Punjab",    "Result": "3.18 t/ha",     "Date": "2026-11-24", "Status": "Completed"},
        {"ID": "PH-006", "Type": "Price",  "Crop": "Onion",     "Location": "Nashik, MH",          "Result": "₹2,100/qtl",    "Date": "2026-11-23", "Status": "Completed"},
        {"ID": "PH-007", "Type": "Yield",  "Crop": "Groundnut", "Location": "Anand, Gujarat",      "Result": "1.85 t/ha",     "Date": "2026-11-22", "Status": "Completed"},
        {"ID": "PH-008", "Type": "Price",  "Crop": "Chilli",    "Location": "Guntur, AP",          "Result": "₹9,450/qtl",    "Date": "2026-11-21", "Status": "Completed"},
        {"ID": "PH-009", "Type": "Yield",  "Crop": "Wheat",     "Location": "Patiala, Punjab",     "Result": "4.02 t/ha",     "Date": "2026-11-20", "Status": "Completed"},
        {"ID": "PH-010", "Type": "Price",  "Crop": "Sugarcane", "Location": "Pune, MH",            "Result": "₹3,200/qtl",    "Date": "2026-11-19", "Status": "Completed"},
        {"ID": "PH-011", "Type": "Yield",  "Crop": "Tomato",    "Location": "Coimbatore, TN",      "Result": "18.5 t/ha",     "Date": "2026-11-18", "Status": "Completed"},
        {"ID": "PH-012", "Type": "Price",  "Crop": "Rice",      "Location": "Warangal, Telangana", "Result": "₹2,080/qtl",    "Date": "2026-11-17", "Status": "Completed"},
    ]
    return pd.DataFrame(records)

# ──────────────────────────────────────────────
# SAMPLE YIELD RESULT (demo)
# ──────────────────────────────────────────────

SAMPLE_YIELD_RESULTS: dict[str, float] = {
    "Rice": 3.42, "Wheat": 4.05, "Cotton": 0.62, "Maize": 3.18,
    "Tomato": 18.5, "Onion": 22.0, "Chilli": 1.85, "Groundnut": 1.72,
    "Sugarcane": 68.5, "Soybean": 1.14, "Bajra": 1.10, "Jowar": 1.05,
    "Mustard": 1.38, "Potato": 24.0, "Banana": 35.0,
}

SAMPLE_PRICE_RESULTS: dict[str, int] = {
    "Rice": 2050, "Wheat": 2300, "Cotton": 7200, "Maize": 1750,
    "Tomato": 1600, "Onion": 1900, "Chilli": 9200, "Groundnut": 5700,
    "Sugarcane": 3200, "Soybean": 4000, "Bajra": 1550, "Jowar": 1600,
    "Mustard": 5100, "Potato": 1200, "Banana": 2800,
}
