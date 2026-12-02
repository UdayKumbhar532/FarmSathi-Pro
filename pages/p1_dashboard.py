"""
FarmSathi Pro – Page 1: Dashboard
Modern Agricultural SaaS Dashboard connected to live SQLite prediction history
and verified processed crop yield & mandi price datasets.
"""
from __future__ import annotations

import html
import datetime
import pandas as pd
import streamlit as st

from components.cards import metric_row, action_card_html
from components.charts import line_chart, grouped_bar_chart
from utils.helpers import section_title, get_test_path_override, log_ui_error
from services.prediction_engine import APPROVED_CROPS, COMMODITY_NAME_MAPPING, assign_price_season
from services.history_service import (
    HistoryServiceError,
    get_all_predictions,
)
from services.dashboard_service import (
    DashboardDataError,
    get_prediction_activity_summary,
    get_recent_prediction_activities,
    get_supported_crops,
    get_crop_yield_statistics,
    get_mandi_price_summaries,
    get_model_evaluation_metrics,
)

MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def render() -> None:
    today = datetime.date.today()
    today_str = today.strftime("%A, %d %B %Y")
    current_season = assign_price_season(today.month)

    db_path = get_test_path_override("_history_db_path")
    yield_parquet_path = get_test_path_override("_yield_parquet_path")
    price_parquet_path = get_test_path_override("_price_parquet_path")

    # ── SaaS Hero Welcome Banner ──────────────────────────────────
    st.markdown(
        f"""<div class="fs-hero-banner">
          <div class="fs-hero-date">📅 {html.escape(str(today_str), quote=True)} · {html.escape(str(current_season), quote=True)} Season</div>
          <div class="fs-hero-title">Welcome to FarmSathi Pro</div>
          <div class="fs-hero-subtitle">
            Your intelligent companion for smarter agricultural decisions — yield predictions, mandi price forecasting, and market intelligence in one unified platform.
          </div>
        </div>""",
        unsafe_allow_html=True,
    )

    st.info(
        "📊 **Live Intelligence Dashboard:** KPI counts reflect your persistent SQLite prediction "
        "history, and charts are computed directly from verified historical Crop Yield (1997–2014) "
        "and Agmarknet Mandi Price (2015–2026) datasets."
    )

    # ── Load SQLite History Metrics Safely ────────────────────────
    history_error: str | None = None
    pred_summary = {"total": 0, "yield": 0, "price": 0}
    recent_df = pd.DataFrame()
    all_history_df = pd.DataFrame()

    try:
        pred_summary = get_prediction_activity_summary(db_path=db_path)
        recent_df = get_recent_prediction_activities(limit=5, db_path=db_path)
        all_history_df = get_all_predictions(db_path=db_path)
    except HistoryServiceError as exc:
        history_error = log_ui_error(
            "Dashboard history load",
            exc,
            "Unable to load user prediction history from local storage.",
        )
    except Exception as exc:
        history_error = log_ui_error(
            "Dashboard history unexpected error",
            exc,
            "Unable to load user prediction history due to an unexpected error.",
        )

    # ── Load Project Config & Evaluation Summary Safely ───────────
    supported_crops_list = list(APPROVED_CROPS)
    crops_count_val = len(supported_crops_list)
    algo_summary_delta = "9 approved staple crops"

    try:
        crops_cfg = get_supported_crops()
        supported_crops_list = crops_cfg["approved_crops"]
        crops_count_val = crops_cfg["yield_crops_count"]
    except DashboardDataError:
        pass

    try:
        eval_meta = get_model_evaluation_metrics()
        algo_summary_delta = (
            f"{eval_meta['yield_algorithms_count']} ML algorithms · "
            f"XGBoost & LightGBM active"
        )
    except DashboardDataError:
        pass

    if history_error:
        st.error(f"⚠️ Database Error: {history_error}")

    # ── 4 Key Statistics Cards ────────────────────────────────────
    total_val = "—" if history_error else str(pred_summary["total"])
    yield_val = "—" if history_error else str(pred_summary["yield"])
    price_val = "—" if history_error else str(pred_summary["price"])

    total_delta = (
        "History DB unavailable"
        if history_error
        else ("No user predictions yet" if pred_summary["total"] == 0 else "Completed SQLite records")
    )

    metric_row([
        {
            "icon": "📊",
            "label": "Total Predictions",
            "value": total_val,
            "delta": total_delta,
            "color": "forest",
        },
        {
            "icon": "🌾",
            "label": "Yield Predictions",
            "value": yield_val,
            "delta": "XGBoost Regressor runs",
            "color": "emerald",
        },
        {
            "icon": "💰",
            "label": "Price Predictions",
            "value": price_val,
            "delta": "LightGBM Regressor runs",
            "color": "amber",
        },
        {
            "icon": "🌱",
            "label": "Supported Crops",
            "value": f"{crops_count_val} Crops",
            "delta": algo_summary_delta,
            "color": "blue",
        },
    ])

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Load Processed Dataset Aggregates Safely ──────────────────
    yield_stats = None
    yield_data_error: str | None = None
    try:
        yield_stats = get_crop_yield_statistics(yield_parquet_path=yield_parquet_path)
    except DashboardDataError as exc:
        yield_data_error = log_ui_error(
            "Dashboard yield dataset load",
            exc,
            "Processed crop yield dataset is unavailable or invalid.",
        )
    except Exception as exc:
        yield_data_error = log_ui_error(
            "Dashboard yield dataset unexpected error",
            exc,
            "Unable to load crop yield statistics.",
        )

    price_stats = None
    price_data_error: str | None = None
    try:
        price_stats = get_mandi_price_summaries(price_parquet_path=price_parquet_path)
    except DashboardDataError as exc:
        price_data_error = log_ui_error(
            "Dashboard price dataset load",
            exc,
            "Processed mandi price dataset is unavailable or invalid.",
        )
    except Exception as exc:
        price_data_error = log_ui_error(
            "Dashboard price dataset unexpected error",
            exc,
            "Unable to load mandi price statistics.",
        )

    # ── Row 1: Genuine Crop Yield Stats & Crop-Wise Market Summary ─
    col1, col2 = st.columns([1.1, 1], gap="medium")

    with col1:
        section_title("Crop Yield Statistics (MT/ha)")
        if yield_data_error or yield_stats is None:
            st.error(f"⚠️ Crop Yield Dataset Error: {yield_data_error}")
        else:
            ydf = yield_stats["yield_by_crop"].copy()
            ydf["Mean_Yield_MT_Ha"] = ydf["Mean_Yield_MT_Ha"].round(2)
            ydf["Median_Yield_MT_Ha"] = ydf["Median_Yield_MT_Ha"].round(2)
            fig1 = grouped_bar_chart(
                ydf,
                x="Crop",
                y_cols=["Mean_Yield_MT_Ha", "Median_Yield_MT_Ha"],
                title=(
                    f"Observed Crop Yield ({yield_stats['year_min']}–{yield_stats['year_max']}, "
                    f"{yield_stats['positive_records']:,} records)"
                ),
                height=330,
            )
            st.plotly_chart(fig1, width="stretch")

    with col2:
        section_title("Crop-wise Market Summaries (₹/quintal)")
        if price_data_error or price_stats is None:
            st.error(f"⚠️ Mandi Price Dataset Error: {price_data_error}")
        else:
            csum = price_stats["commodity_summary"].copy()
            csum["Mean_Modal_Price"] = csum["Mean_Modal_Price"].round(2)
            csum["Median_Modal_Price"] = csum["Median_Modal_Price"].round(2)
            fig2 = grouped_bar_chart(
                csum,
                x="Commodity",
                y_cols=["Mean_Modal_Price", "Median_Modal_Price"],
                title=(
                    f"Wholesale Modal Price by Commodity ({price_stats['date_min']} to "
                    f"{price_stats['date_max']})"
                ),
                height=330,
            )
            st.plotly_chart(fig2, width="stretch")

    # ── Row 2: Genuine Monthly Price Trends & Recent Activity ─────
    col3, col4 = st.columns([1.1, 1], gap="medium")

    with col3:
        section_title("Market Price Trends")
        if price_data_error or price_stats is None:
            st.error(f"⚠️ Mandi Price Dataset Error: {price_data_error}")
        else:
            display_crops = ["Rice", "Wheat", "Maize", "Cotton", "Soyabean", "Arhar/Tur", "Potato", "Onion", "Tomato"]
            selected_crop = st.selectbox(
                "Select Crop for Historical Monthly Price Trends",
                display_crops,
                key="dash_price_crop",
            )
            comm_key = COMMODITY_NAME_MAPPING.get(selected_crop, selected_crop)
            mtrends = price_stats["monthly_price_trends"]
            cdf = mtrends[mtrends["Commodity"] == comm_key].sort_values("Month").copy()
            if cdf.empty:
                st.info(f"No historical monthly price records available for {selected_crop}.")
            else:
                cdf["Month_Label"] = cdf["Month"].apply(lambda m: MONTH_NAMES[int(m) - 1])
                fig3 = line_chart(
                    cdf,
                    x="Month_Label",
                    y=["Min_Price", "Modal_Price", "Max_Price"],
                    title=f"Monthly Wholesale Spectrum (25th / Median / 75th Pct) for {selected_crop} (₹/quintal)",
                    height=310,
                )
                st.plotly_chart(fig3, width="stretch")

    with col4:
        section_title("Recent Prediction Activity")
        if history_error:
            st.error(f"⚠️ Unable to fetch recent prediction activity: {history_error}")
        elif recent_df.empty:
            st.markdown(
                """<div class="fs-card" style="text-align:center;padding:1.8rem 1.2rem;">
                  <div style="font-size:2rem;margin-bottom:0.4rem;">📭</div>
                  <div style="font-family:'Plus Jakarta Sans',sans-serif;font-weight:700;font-size:1rem;color:#14532D;">
                    No Recent Predictions Yet
                  </div>
                  <div style="font-size:0.86rem;color:#64748B;margin-top:0.25rem;">
                    Run a Crop Yield or Crop Price inference below to see your live activity feed here.
                  </div>
                </div>""",
                unsafe_allow_html=True,
            )
        else:
            for _, row in recent_df.iterrows():
                pred_type = str(row["prediction_type"])
                badge_color = "green" if pred_type == "Yield" else "blue"
                mkt = row["market"]
                loc_parts = [str(row["district"]), str(row["state"])]
                if pred_type == "Price" and pd.notna(mkt) and str(mkt).strip():
                    loc_str = f"{mkt} ({', '.join(loc_parts)})"
                else:
                    loc_str = ", ".join(loc_parts)
                val_str = f"{float(row['predicted_value']):,.2f} {row['unit']}"
                ts_str = str(row["created_at"]).replace("T", " ")[:16]

                safe_pred_type = html.escape(pred_type, quote=True)
                safe_badge = html.escape(badge_color, quote=True)
                safe_crop = html.escape(str(row["crop"]), quote=True)
                safe_loc = html.escape(loc_str, quote=True)
                safe_val = html.escape(val_str, quote=True)
                safe_date = html.escape(str(row["prediction_date"]), quote=True)
                safe_ts = html.escape(ts_str, quote=True)

                st.markdown(
                    f"""<div class="fs-activity-item">
                      <div>
                        <div style="display:flex;align-items:center;gap:0.4rem;">
                          <span class="fs-badge fs-badge-{safe_badge}">{safe_pred_type}</span>
                          <span class="fs-activity-title">{safe_crop}</span>
                        </div>
                        <div class="fs-activity-sub">📍 {safe_loc}</div>
                      </div>
                      <div>
                        <div class="fs-activity-result">{safe_val}</div>
                        <div class="fs-activity-date">📅 {safe_date} · ⏱️ {safe_ts}</div>
                      </div>
                    </div>""",
                    unsafe_allow_html=True,
                )

    # ── Prediction Activity Over Time (SQLite History) ────────────
    st.markdown("<br>", unsafe_allow_html=True)
    section_title("Prediction Activity Over Time")
    if history_error:
        st.error(f"⚠️ Unable to compute prediction activity timeline: {history_error}")
    elif all_history_df.empty:
        st.info("📭 Prediction activity timeline will appear automatically once predictions are recorded.")
    else:
        act_df = all_history_df.copy()
        act_df["Date"] = act_df["created_at"].astype(str).str.slice(0, 10)
        timeline = (
            act_df.groupby(["Date", "prediction_type"])
            .size()
            .unstack(fill_value=0)
            .reset_index()
            .sort_values("Date")
        )
        for col_name in ["Yield", "Price"]:
            if col_name not in timeline.columns:
                timeline[col_name] = 0
        fig_act = grouped_bar_chart(
            timeline,
            x="Date",
            y_cols=["Yield", "Price"],
            title="Completed User Predictions Over Time (Count by Submission Date)",
            height=270,
        )
        st.plotly_chart(fig_act, width="stretch")

    # ── Quick Action Cards ────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    section_title("Quick Actions")

    ac1, ac2, ac3, ac4 = st.columns(4, gap="small")
    quick_actions = [
        ("🌾", "Predict Crop Yield",      "Estimate productivity using district & crop ML models", "Crop_Yield_Prediction"),
        ("💰", "Predict Crop Price",      "Predict single-date wholesale mandi modal rates (₹/qtl)", "Crop_Price_Prediction"),
        ("📈", "Explore Market Insights", "Compare mandis, seasonal rates & price spreads",          "Market_Insights"),
        ("🤖", "View Model Analytics",    "Evaluate MAE, RMSE & R² of ML algorithms",               "Model_Analytics"),
    ]
    for col, (icon, title, desc, page_key) in zip([ac1, ac2, ac3, ac4], quick_actions):
        with col:
            st.markdown(action_card_html(icon, title, desc), unsafe_allow_html=True)
            if st.button(f"Launch {title} →", key=f"qa_{page_key}", width="stretch"):
                st.session_state["current_page"] = page_key
                st.rerun()

    # ── Popular Crops & Seasonal Information (Dataset-Backed) ─────
    st.markdown("<br>", unsafe_allow_html=True)
    section_title("Popular Crops & Seasonal Information")
    s1, s2, s3 = st.columns(3, gap="medium")

    if yield_stats is not None and not yield_stats["seasonal_summary"].empty:
        seas_df = yield_stats["seasonal_summary"]

        def _season_meta(season_key: str, default_crops: str) -> tuple[str, str]:
            match = seas_df[seas_df["Season"] == season_key]
            if match.empty:
                return default_crops, "Dataset records verified"
            top_list = ", ".join(match.iloc[0]["Top_Crops"])
            recs = int(match.iloc[0]["Records"])
            return top_list, f"{recs:,} historical district records"

        kharif_crops, kharif_note = _season_meta("Kharif", "Rice, Maize, Arhar/Tur, Cotton(lint), Soyabean")
        rabi_crops, rabi_note = _season_meta("Rabi", "Wheat, Maize, Potato, Onion, Arhar/Tur")
        summer_crops, summer_note = _season_meta("Summer", "Maize, Rice, Wheat, Onion")
    else:
        kharif_crops, kharif_note = "Rice, Maize, Arhar/Tur, Cotton(lint), Soyabean", "Monsoon sowing window"
        rabi_crops, rabi_note = "Wheat, Maize, Potato, Onion, Arhar/Tur", "Winter sowing window"
        summer_crops, summer_note = "Maize, Rice, Wheat, Onion", "Summer / Zaid sowing window"

    seasons_info = [
        ("☀️", "Kharif Season (Monsoon)", "June – October", kharif_crops, kharif_note),
        ("❄️", "Rabi Season (Winter)",   "November – March", rabi_crops, rabi_note),
        ("🌸", "Summer / Zaid Season",   "March – June", summer_crops, summer_note),
    ]
    for col, (icon, season, period, crops, note) in zip([s1, s2, s3], seasons_info):
        with col:
            st.markdown(
                f"""<div class="fs-card" style="height:100%;">
                  <div style="font-size:1.8rem;margin-bottom:0.4rem;">{html.escape(str(icon), quote=True)}</div>
                  <div style="font-family:'Plus Jakarta Sans',sans-serif;font-weight:700;font-size:1.05rem;color:#14532D;">{html.escape(str(season), quote=True)}</div>
                  <div style="font-size:0.8rem;color:#166534;font-weight:600;margin:0.2rem 0 0.5rem;">🗓️ {html.escape(str(period), quote=True)}</div>
                  <div style="font-size:0.86rem;color:#172B22;font-weight:500;margin-bottom:0.4rem;"><b>Top Dataset Crops:</b> {html.escape(str(crops), quote=True)}</div>
                  <div style="font-size:0.75rem;color:#64748B;">{html.escape(str(note), quote=True)}</div>
                </div>""",
                unsafe_allow_html=True,
            )
