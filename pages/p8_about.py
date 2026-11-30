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
    ("🐼", "Pandas",          "Data Wrangling & Time-series Analysis"),
    ("🔢", "NumPy",           "Vectorized Mathematical Computing"),
    ("🤖", "Scikit-learn",    "Preprocessing & Baseline ML Models"),
    ("🌲", "XGBoost",         "Extreme Gradient Boosted Decision Trees"),
    ("📊", "Plotly Express",  "Interactive Vector Charts & Tooltips"),
    ("🗄️", "SQLite",          "Prediction History Storage (Phase 2)"),
]

ALGORITHMS = [
    (
        "📏 1. Multiple Linear Regression",
        "A parametric supervised regression technique that estimates the linear mathematical relationship between independent feature variables (soil pH, rainfall, fertilizer) and the target dependent variable (crop yield or mandi modal price). Serves as a transparent and fast baseline model.",
        "Strengths: High interpretability, rapid inference, zero hyperparameter overhead.",
        "Limitations: Inadequate for modeling complex non-linear agronomic interactions.",
    ),
    (
        "🌳 2. Decision Tree Regressor (CART)",
        "A non-parametric algorithm that recursively partitions feature space into homogenous sub-regions based on variance reduction criteria (Mean Squared Error). Effectively models multi-threshold environmental conditions like temperature cutoff points.",
        "Strengths: Captures non-linear thresholds and feature splits naturally.",
        "Limitations: Highly sensitive to data variance and prone to overfitting without depth pruning.",
    ),
    (
        "🌲 3. Random Forest Regressor",
        "An ensemble bagging architecture that constructs a collection of de-correlated decision trees trained over bootstrap data subsets with random feature subsampling. The final output is aggregated across all trees, significantly dampening model variance.",
        "Strengths: Exceptional resistance to overfitting, robust to noisy outliers, handles missing feature values.",
        "Limitations: Higher memory footprint and slower inference compared to a single tree.",
    ),
    (
        "⚡ 4. XGBoost Regressor (Extreme Gradient Boosting)",
        "An advanced scalable gradient tree boosting framework that builds sequential trees where each subsequent tree optimizes the negative gradient (residuals) of the loss function. Employs second-order Taylor expansion and L1/L2 regularization terms to prevent overfitting.",
        "Strengths: State-of-the-art predictive accuracy, built-in regularization, handles sparse agricultural data.",
        "Limitations: Requires extensive hyperparameter calibration (learning rate, max depth, subsample).",
    ),
]

OBJECTIVES = [
    ("🌾", "Estimate Agricultural Crop Yield", "Predict expected yield per hectare using historical production, soil classification, irrigation type, and weather inputs."),
    ("💰", "Forecast Wholesale Mandi Selling Prices", "Forecast expected modal prices in APMC mandis to empower farmers in timing market sales effectively."),
    ("📈", "Analyze Agricultural Market Trends", "Provide visual transparency into price spreads, seasonal arrival cycles, and inter-mandi price dynamics."),
    ("🤖", "Benchmark Machine Learning Algorithms", "Rigorously evaluate four diverse regression architectures (Linear, Tree, Bagging, Boosting) under standard MAE, RMSE, and R² metrics."),
    ("📱", "Democratize Agricultural Intelligence", "Bridge the technology gap for Indian farmers and agronomists with an accessible, high-performance web interface."),
]

FUTURE_ROADMAP = [
    ("🌦️", "Real-Time IMD Weather API Integration", "Direct integration with Indian Meteorological Department feeds for dynamic rainfall and temperature nowcasting."),
    ("🌐", "Broader Commodity Coverage", "Expand coverage from 15 core crops to 60+ horticulture, floriculture, and cash crop varieties across all 28 Indian states."),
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
              • Agmarknet mandi daily arrivals & modal rates<br>
              • Ministry of Agriculture crop production statistics<br>
              • IMD gridded seasonal rainfall & temperature records<br>
              • Soil profile data (ICAR / National Bureau of Soil Survey)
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
              • Feature encoding (One-Hot & Target Encoding)<br>
              • StandardScaler normalization & scaling<br>
              • Multiple Linear Regression & CART Decision Trees<br>
              • Random Forest & XGBoost Ensembles with K-Fold CV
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
        ("📦", "Data Ingestion", "Government repositories & Agmarknet feeds"),
        ("🧹", "Preprocessing", "Outlier handling, missing value imputation"),
        ("⚙️", "Feature Engineering", "Soil-weather interaction & time lags"),
        ("🏋️", "Model Training", "Train 4 regression architectures"),
        ("📊", "Evaluation", "Benchmarking via MAE, RMSE & R²"),
        ("🔮", "Inference Pipeline", "Dual yield and price forecasting"),
        ("📈", "Data Visualization", "Plotly charts & tabular reports"),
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
        "📊 Primary Benchmark Data Sources (Phase 2 Integration)",
        """
        <table style="width:100%;border-collapse:collapse;font-size:0.86rem;line-height:1.6;">
          <tr style="border-bottom:1px solid #BBF7D0;"><td style="padding:0.4rem 0;font-weight:700;color:#14532D;width:240px;">Agmarknet Portal (DMI)</td><td>Wholesale daily arrivals, minimum, maximum and modal commodity prices across 2,400+ APMC mandis.</td></tr>
          <tr style="border-bottom:1px solid #BBF7D0;"><td style="padding:0.4rem 0;font-weight:700;color:#14532D;">Open Government Data (data.gov.in)</td><td>District-wise historical crop production, acreage statistics and agricultural census figures spanning 1997–2024.</td></tr>
          <tr style="border-bottom:1px solid #BBF7D0;"><td style="padding:0.4rem 0;font-weight:700;color:#14532D;">Indian Meteorological Dept (IMD)</td><td>High-resolution gridded daily rainfall (0.25° x 0.25°) and mean temperature datasets.</td></tr>
          <tr><td style="padding:0.4rem 0;font-weight:700;color:#14532D;">NBSS & LUP / ICAR</td><td>Soil classifications (Alluvial, Black/Regur, Red, Laterite, Sandy Loam) and macronutrient profiles.</td></tr>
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
          <tr><td style="padding:0.3rem 0;color:#14532D;font-weight:700;">Academic Stage</td><td>B.Tech Computer Science and Engineering Major Project · Phase 1 (Frontend & UI/UX)</td></tr>
          <tr><td style="padding:0.3rem 0;color:#14532D;font-weight:700;">Release Version</td><td>v1.2.0 (Modern SaaS Design System)</td></tr>
          <tr><td style="padding:0.3rem 0;color:#14532D;font-weight:700;">Framework & UI</td><td>Python 3.11 · Streamlit · Custom CSS3 Modular Architecture · Plotly Interactive Vector Engine</td></tr>
          <tr><td style="padding:0.3rem 0;color:#14532D;font-weight:700;">Upcoming Phase 2</td><td>Live Model Training, Real-time Agmarknet & IMD API Connectors, SQLite Database Layer</td></tr>
        </table>
        """,
    )
