# FarmSathi Pro 🌿

**AI-Powered Agricultural Intelligence Platform**
> Your Smart Companion for Better Farming

---

## 📌 Project Overview

FarmSathi Pro is a modern agricultural SaaS web application built with Python and Streamlit. It helps Indian farmers estimate crop yield, predict market selling prices, explore agricultural market trends, and compare machine-learning algorithm performance.

This repository contains **Phase 1 – Frontend** only. All data shown is demo/sample data for UI demonstration purposes.

---

## 🚀 Quick Start

### 1. Prerequisites

- Python 3.10 or higher
- pip

### 2. Clone / Download

```bash
git clone <your-repo-url>
cd "FarmSathi pro"
```

### 3. Create a Virtual Environment (Recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Application

```bash
streamlit run app.py
```

The app will open automatically at **http://localhost:8501**

---

## 📁 Project Structure

```
FarmSathi pro/
│
├── app.py                    ← Main entry point
├── requirements.txt          ← Python dependencies
├── README.md
│
├── pages/                    ← 8 application pages
│   ├── __init__.py
│   ├── p1_dashboard.py       ← Dashboard
│   ├── p2_yield.py           ← Crop Yield Prediction
│   ├── p3_price.py           ← Crop Price Prediction
│   ├── p4_market.py          ← Market Insights
│   ├── p5_analytics.py       ← Model Analytics
│   ├── p6_history.py         ← Prediction History
│   ├── p7_reports.py         ← Reports & Downloads
│   └── p8_about.py           ← About Project
│
├── components/               ← Reusable UI components
│   ├── __init__.py
│   ├── sidebar.py            ← Left sidebar navigation
│   ├── header.py             ← Top header bar
│   ├── cards.py              ← Stat, result & action cards
│   └── charts.py             ← Plotly chart wrappers
│
├── utils/                    ← Utility modules
│   ├── __init__.py
│   ├── sample_data.py        ← All demo/sample data (Phase 1)
│   ├── formatting.py         ← Number & currency formatting
│   └── helpers.py            ← CSS loader, page header, info panels
│
├── assets/
│   └── styles/
│       └── main.css          ← Global design system stylesheet
│
└── data/
    └── demo/                 ← (Placeholder for Phase 2 datasets)
```

---

## 🖥️ Application Sections

| # | Page | Description |
|---|------|-------------|
| 1 | 🏠 Dashboard | Agricultural overview, KPIs, quick actions |
| 2 | 🌾 Crop Yield Prediction | Estimate crop production (demo form) |
| 3 | 💰 Crop Price Prediction | Forecast market selling price (demo) |
| 4 | 📊 Market Insights | Price trends, seasonal analysis, comparisons |
| 5 | 🤖 Model Analytics | ML algorithm performance comparison |
| 6 | 📋 Prediction History | View, search & download prediction records |
| 7 | 📄 Reports & Downloads | Generate & export CSV reports |
| 8 | ℹ️ About Project | Project info, methodology, tech stack |

---

## 🎨 Design System

| Token | Value |
|-------|-------|
| Primary Green | `#176B45` |
| Dark Green | `#104B32` |
| Secondary Green | `#4CAF50` |
| Light Green | `#EAF5EC` |
| Background | `#F7F9F6` |
| Font | Inter (Google Fonts) |

---

## 🔮 Phase 2 (Planned – Backend)

- [ ] Real agricultural dataset integration (data.gov.in, Agmarknet)
- [ ] Data cleaning & feature engineering pipelines
- [ ] Linear Regression, Decision Tree, Random Forest, XGBoost training
- [ ] Model evaluation & best-model selection
- [ ] SQLite prediction history database
- [ ] Real market data API integration
- [ ] PDF report generation
- [ ] Hindi / Telugu language interface

---

## ⚠️ Important Notes

- **All prediction results in Phase 1 are sample demo values.** They are clearly labelled and do not represent real model outputs.
- Do not use Phase 1 predictions for actual farming decisions.
- Backend integration will replace all demo data with real trained models.

---

## 📄 License

This project is developed as an academic final-year B.Tech CSE project.

---

*Built with ❤️ using Python & Streamlit · FarmSathi Pro v1.0.0*
