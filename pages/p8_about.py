"""
FarmSathi Pro – Page 8: About Project
Academic documentation, system architecture, methodology workflow & algorithm explanations
"""
from __future__ import annotations
import streamlit as st
from utils.helpers import section_title, info_panel

TECH_STACK = [
    ("🐍", "Python 3.11+",    "Backend & Scientific Computing"),
    ("⚡", "Streamlit",       "Web Application & Reactive State"),
    ("🎨", "HTML5 & CSS3",    "Custom SaaS Design System & Layouts"),
    ("✨", "JavaScript",      "Client-side Interactive Elements"),
    ("🐼", "Pandas & PyArrow","Parquet Wrangling & Time-Series"),
    ("🔢", "NumPy",           "Vectorized Mathematical Computing"),
    ("🤖", "Scikit-learn",    "Ridge, CART & Random Forest"),
    ("🌲", "XGBoost & LightGBM","Live Yield & Price Inference Engines"),
    ("📊", "Plotly Express",  "Interactive Vector Charts & Tooltips"),
    ("🗄️", "SQLite",          "Persistent Prediction History Store"),
]

ALGORITHMS = [
    (
        "📏 1. Ridge Regression (L2 Linear Baseline)",
        "A parametric L2-regularized linear regression model used as a fast linear benchmark across encoded geographic, seasonal, commodity, and lagged features.",
        "Strengths: High interpretability, rapid training & inference, L2 coefficient shrinkage.",
        "Limitations: Linear decision surface cannot capture complex non-linear regional or seasonal interactions.",
    ),
    (
        "🌳 2. Decision Tree Regressor (CART)",
        "A non-parametric algorithm that recursively partitions feature space into homogeneous regions using MSE variance reduction.",
        "Strengths: Captures non-linear thresholds and feature splits naturally.",
        "Limitations: Higher variance on regional anomalies and unseen categorical intersections.",
    ),
    (
        "🌲 3. Random Forest Regressor",
        "An ensemble bagging architecture combining multiple de-correlated decision trees over bootstrapped subsets for variance reduction.",
        "Strengths: Robust to noisy outliers and reduces single-tree variance.",
        "Limitations: Higher memory footprint and multi-hundred-second training runtime on 2.85M mandi rows.",
    ),
    (
        "⚡ 4. XGBoost Regressor (Selected Yield Production Model)",
        "Gradient boosted decision trees using histogram binning (`hist`), L1/L2 regularization, and balanced generalization — selected for Crop Yield estimation (Test MAE 1.1270 MT/ha, Test R² 0.7888).",
        "Strengths: Lowest Yield Test & Validation MAE, sub-millisecond inference, strong outlier stability.",
        "Limitations: Requires careful tree-depth and learning-rate tuning.",
    ),
    (
        "🍃 5. LightGBM Regressor (Selected Price Production Model)",
        "Leaf-wise gradient boosted decision trees with native missing-value routing (`np.nan`) — selected for single-date Crop Price inference on Agmarknet mandis (Full-Test MAE ₹229.51/qtl, WAPE 8.43%, Test R² 0.9258).",
        "Strengths: Native missing-lag handling, ~7× faster training than Random Forest, #1 rank on Known Markets.",
        "Limitations: Cold-start accuracy depends on District–Season–Commodity fallback context when recent lags are absent.",
    ),
    (
        "🐱 6. CatBoost Regressor (Evaluated Benchmark Candidate)",
        "Symmetric (oblivious) gradient boosted tree ensemble benchmarked across both Crop Yield and Crop Price holdout evaluations.",
        "Strengths: Competitive holdout R² on static benchmarks.",
        "Limitations: Exhibited validation instability on vegetable yield outliers (Val R² = 0.2030) and slower training latency.",
    ),
]

OBJECTIVES = [
    ("🌾", "Estimate Agricultural Crop Yield", "Predict expected crop yield (MT/ha) and gross farm output across 9 approved crops using historical Ministry of Agriculture district baselines."),
    ("💰", "Forecast Single-Date Mandi Selling Prices", "Predict single-date wholesale APMC modal prices (₹/quintal) using APMC normalization, strictly prior lag quotes, and cold-start fallback medians."),
    ("📈", "Analyze Historical Market Trends", "Explore genuine observed wholesale Agmarknet rates across 2015, 2020, 2025, and partial 2026 without interpolating gap periods."),
    ("🤖", "Benchmark Six ML Architectures", "Rigorously evaluate 6 regression models (Ridge, Decision Tree, Random Forest, XGBoost, LightGBM, CatBoost) with temporal validation and holdout splits."),
    ("📱", "Persist & Export Agricultural Intelligence", "Store live predictions in SQLite history and generate structured CSV reports backed strictly by verified datasets and evaluation JSONs."),
]

FUTURE_ROADMAP = [
    ("🌦️", "Real-Time IMD Weather API Integration", "Direct integration with Indian Meteorological Department feeds for dynamic rainfall and temperature nowcasting."),
    ("🌐", "Broader Commodity Coverage", "Expand coverage beyond the 9 approved core commodities to additional pulses, spices, and horticulture varieties."),
    ("🗣️", "Multilingual Regional Localization", "Full interface translation into Hindi, Telugu, Tamil, Marathi, Punjabi, and Bengali for seamless farmer accessibility."),
    ("📱", "Offline-First Mobile PWA", "Progressive Web Application with lightweight client-side cache for remote farming areas with unstable internet connectivity."),
    ("🔔", "WhatsApp & SMS Price Alerts", "Automated notifications when local APMC mandi modal rates cross designated farmer threshold targets."),
    ("🛰️", "Satellite NDVI Remote Sensing", "Integration of Sentinel-2 and Landsat vegetation index imagery for macro-level canopy health and yield validation."),
]


def render() -> None:
    # ── 1. About FarmSathi Pro Hero Banner ─────────────────────────
    st.markdown(
        """<div class="fs-hero-banner">
          <div class="fs-hero-date">🎓 B.Tech Computer Science & Engineering Major Project</div>
          <div class="fs-hero-title">About FarmSathi Pro</div>
          <div class="fs-hero-subtitle">
            An AI-Powered Agricultural Decision Support Platform engineered to empower Indian farmers, researchers and agronomists with predictive yield estimation, mandi price forecasting and market intelligence.
          </div>
        </div>""",
        unsafe_allow_html=True,
    )

    # ── 2. Problem Statement ──────────────────────────────────────
    section_title("1. Problem Statement")
    st.markdown(
        """<div class="fs-card">
        <p style="font-size:0.92rem;color:#172B22;line-height:1.75;margin:0;">
          Indian agriculture supports over 58% of the country's rural livelihoods, yet small and marginal farmers remain acutely vulnerable to two major risks: 
          <b>unpredictable crop productivity</b> and <b>severe wholesale mandi price volatility</b>. 
          Without accessible scientific tools to estimate yield before harvest or forecast selling prices before dispatching produce to regulated mandis (APMCs), farmers frequently experience distress selling, post-harvest losses, and financial instability. 
          <b>FarmSathi Pro</b> addresses this information asymmetry by deploying machine learning algorithms on historical agronomic and market data, delivering transparent and actionable insights through a modern digital platform.
        </p>
        </div>""",
        unsafe_allow_html=True,
    )

    # ── 3. Project Objectives ─────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    section_title("2. Project Objectives")
    for icon, title, desc in OBJECTIVES:
        st.markdown(
            f"""<div style="display:flex;align-items:flex-start;gap:0.85rem;padding:0.8rem 1.1rem;background:#FFFFFF;border:1px solid #E5E7EB;border-radius:10px;margin-bottom:0.55rem;box-shadow:0 1px 2px rgba(0,0,0,0.03);">
              <div style="font-size:1.6rem;flex-shrink:0;">{icon}</div>
              <div>
                <div style="font-family:'Plus Jakarta Sans',sans-serif;font-weight:700;color:#14532D;font-size:0.95rem;">{title}</div>
                <div style="font-size:0.84rem;color:#64748B;margin-top:0.15rem;line-height:1.45;">{desc}</div>
              </div>
            </div>""",
            unsafe_allow_html=True,
        )

    # ── 4. System Architecture ────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    section_title("3. System Architecture")
    arch_cols = st.columns(3)
    with arch_cols[0]:
        st.markdown(
            """<div class="fs-card" style="height:100%;">
            <div style="font-size:1.5rem;margin-bottom:0.4rem;">🗄️</div>
            <div style="font-family:'Plus Jakarta Sans',sans-serif;font-weight:700;color:#14532D;font-size:1rem;margin-bottom:0.3rem;">Data Layer</div>
            <div style="font-size:0.82rem;color:#64748B;line-height:1.5;">
              • Agmarknet mandi modal prices (2015, 2020, 2025, partial 2026)<br>
              • Ministry of Agriculture crop yield statistics (1997–2014)<br>
              • Training-only District–Crop & District–Season fallback baselines<br>
              • SQLite persistent user prediction history store
            </div>
            </div>""",
            unsafe_allow_html=True,
        )
    with arch_cols[1]:
        st.markdown(
            """<div class="fs-card" style="height:100%;">
            <div style="font-size:1.5rem;margin-bottom:0.4rem;">⚙️</div>
            <div style="font-family:'Plus Jakarta Sans',sans-serif;font-weight:700;color:#14532D;font-size:1rem;margin-bottom:0.3rem;">Predictive ML Engine</div>
            <div style="font-size:0.82rem;color:#64748B;line-height:1.5;">
              • Leakage-free categorical encoding & APMC normalization<br>
              • Chronological splits & strict Lag-1 / cyclical features<br>
              • Live XGBoost (Yield) & LightGBM (Price) inference<br>
              • Benchmarked against Ridge, CART, RF & CatBoost
            </div>
            </div>""",
            unsafe_allow_html=True,
        )
    with arch_cols[2]:
        st.markdown(
            """<div class="fs-card" style="height:100%;">
            <div style="font-size:1.5rem;margin-bottom:0.4rem;">💻</div>
            <div style="font-family:'Plus Jakarta Sans',sans-serif;font-weight:700;color:#14532D;font-size:1rem;margin-bottom:0.3rem;">Presentation Layer</div>
            <div style="font-size:0.82rem;color:#64748B;line-height:1.5;">
              • Streamlit reactive application engine<br>
              • Modular SaaS CSS design system (6 style sheets)<br>
              • Plotly dynamic vector charts & interactive tooltips<br>
              • Responsive client layouts for desktop and mobile
            </div>
            </div>""",
            unsafe_allow_html=True,
        )

    # ── 5. Machine Learning Methodology Workflow ──────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    section_title("4. End-to-End Machine Learning Methodology")
    pipeline_steps = [
        ("📦", "Data Ingestion", "Processed Parquet agricultural & Agmarknet feeds"),
        ("🧹", "Preprocessing", "APMC normalization & outlier isolation"),
        ("⚙️", "Feature Engineering", "Cyclical dates & strict prior price lags"),
        ("🏋️", "Model Training", "Evaluate 6 regression architectures"),
        ("📊", "Evaluation", "Benchmark MAE, RMSE, R² & WAPE"),
        ("🔮", "Inference Pipeline", "Live XGBoost Yield & LightGBM Price"),
        ("📈", "Persistence & Export", "SQLite history, Plotly charts & CSVs"),
    ]
    p_cols = st.columns(len(pipeline_steps))
    for col, (icon, step_name, step_desc) in zip(p_cols, pipeline_steps):
        with col:
            st.markdown(
                f"""<div style="background:#F0FDF4;border:1px solid #BBF7D0;border-radius:10px;padding:0.75rem 0.45rem;text-align:center;min-height:130px;display:flex;flex-direction:column;justify-content:center;align-items:center;">
                  <div style="font-size:1.4rem;">{icon}</div>
                  <div style="font-family:'Plus Jakarta Sans',sans-serif;font-size:0.82rem;font-weight:700;color:#14532D;margin:0.25rem 0 0.15rem 0;">{step_name}</div>
                  <div style="font-size:0.7rem;color:#64748B;line-height:1.3;">{step_desc}</div>
                </div>""",
                unsafe_allow_html=True,
            )

    # ── 6. Algorithms Used ────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    section_title("5. Machine Learning Regression Algorithms Detailed")
    for title, desc, pros, cons in ALGORITHMS:
        with st.expander(title, expanded=False):
            st.markdown(
                f"""<div style="font-size:0.88rem;color:#172B22;line-height:1.65;margin-bottom:0.6rem;">
                {desc}
                </div>
                <div style="display:flex;gap:0.5rem;flex-wrap:wrap;">
                  <span class="fs-badge fs-badge-green">{pros}</span>
                  <span class="fs-badge fs-badge-gray">{cons}</span>
                </div>""",
                unsafe_allow_html=True,
            )

    # ── 7. Technology Stack ───────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    section_title("6. Software Technology Stack")
    t_cols = st.columns(5)
    for i, (icon, tech_name, tech_role) in enumerate(TECH_STACK):
        with t_cols[i % 5]:
            st.markdown(
                f"""<div style="background:#FFFFFF;border:1px solid #E5E7EB;border-radius:10px;padding:0.9rem 0.6rem;text-align:center;margin-bottom:0.6rem;box-shadow:0 1px 3px rgba(0,0,0,0.04);">
                  <div style="font-size:1.8rem;margin-bottom:0.3rem;">{icon}</div>
                  <div style="font-family:'Plus Jakarta Sans',sans-serif;font-size:0.86rem;font-weight:700;color:#14532D;">{tech_name}</div>
                  <div style="font-size:0.72rem;color:#64748B;margin-top:0.15rem;line-height:1.3;">{tech_role}</div>
                </div>""",
                unsafe_allow_html=True,
            )

    # ── 8. Dataset Information ────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    section_title("7. Agricultural Datasets & Sources")
    info_panel(
        "📊 Primary Benchmark Data Sources (Verified Processed Datasets)",
        """
        <table style="width:100%;border-collapse:collapse;font-size:0.86rem;line-height:1.6;">
          <tr style="border-bottom:1px solid #BBF7D0;"><td style="padding:0.4rem 0;font-weight:700;color:#14532D;width:240px;">Agmarknet Portal (DMI)</td><td>3,157,735 processed wholesale modal/min/max price records across 9 approved commodities (2015, 2020, 2025, partial 2026 through 2026-04-20).</td></tr>
          <tr style="border-bottom:1px solid #BBF7D0;"><td style="padding:0.4rem 0;font-weight:700;color:#14532D;">Crop Yield Dataset</td><td>65,636 processed positive-yield district-crop-season records (1997–2014) across 9 staple crops; 230 zero-yield rows isolated cleanly.</td></tr>
          <tr style="border-bottom:1px solid #BBF7D0;"><td style="padding:0.4rem 0;font-weight:700;color:#14532D;">SQLite Prediction Store</td><td>Persistent local database storing validated user-submitted Yield and Price inference records with idempotent deduplication.</td></tr>
          <tr><td style="padding:0.4rem 0;font-weight:700;color:#14532D;">Phase 3 Evaluation Audits</td><td>Temporal holdout benchmarks across all 6 algorithms per pipeline (Ridge, CART, Random Forest, XGBoost, LightGBM, CatBoost).</td></tr>
        </table>
        """,
    )

    # ── 9. Future Roadmap ─────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    section_title("8. Future Enhancements & Engineering Roadmap")
    f_cols = st.columns(3)
    for i, (icon, item_title, item_desc) in enumerate(FUTURE_ROADMAP):
        with f_cols[i % 3]:
            st.markdown(
                f"""<div class="fs-card" style="height:100%;margin-bottom:0.75rem;">
                  <div style="font-size:1.6rem;margin-bottom:0.35rem;">{icon}</div>
                  <div style="font-family:'Plus Jakarta Sans',sans-serif;font-weight:700;font-size:0.92rem;color:#14532D;margin-bottom:0.3rem;">{item_title}</div>
                  <div style="font-size:0.8rem;color:#64748B;line-height:1.45;">{item_desc}</div>
                </div>""",
                unsafe_allow_html=True,
            )

    # ── 10. Project Identification Footer ─────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    info_panel(
        "📌 Project Identification & Academic Documentation",
        """
        <table style="width:100%;border-collapse:collapse;font-size:0.86rem;">
          <tr><td style="padding:0.3rem 0;color:#14532D;font-weight:700;width:220px;">Project Name</td><td>FarmSathi Pro (AI-Powered Agricultural Intelligence Platform)</td></tr>
          <tr><td style="padding:0.3rem 0;color:#14532D;font-weight:700;">Academic Stage</td><td>B.Tech Computer Science and Engineering Major Project · Phase 4 (Full End-to-End Integration)</td></tr>
          <tr><td style="padding:0.3rem 0;color:#14532D;font-weight:700;">Release Version</td><td>v4.0.0 (Live ML, SQLite Persistence & Market Analytics)</td></tr>
          <tr><td style="padding:0.3rem 0;color:#14532D;font-weight:700;">Framework & Stack</td><td>Python · Streamlit · XGBoost · LightGBM · Scikit-learn · SQLite · Plotly</td></tr>
          <tr><td style="padding:0.3rem 0;color:#14532D;font-weight:700;">Active Engines</td><td>Live XGBoost Yield & LightGBM Price Inference, SQLite History & Real CSV Reporting</td></tr>
        </table>
        """,
    )
