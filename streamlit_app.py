# =====================================================================
# PGCB Hourly Demand — Interactive Streamlit Dashboard (Part B)
#
# Reads the 5 files exported by the Colab notebook:
#   pgcb_dashboard_data.csv        (full hourly history)
#   pgcb_dashboard_data_daily.csv  (daily aggregation, for fast overview)
#   pgcb_forecast_results.csv      (test-period actual/forecast/CI/anomaly)
#   pgcb_model_metrics.csv         (MAE/RMSE/MAPE per model)
#   pgcb_meta.json                 (true date range + best model)
#
# All 5 files must sit in the SAME FOLDER as this script (locally or
# in the same GitHub repo, if deploying on share.streamlit.io).
#
# Run locally:   streamlit run streamlit_app.py
# =====================================================================

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

# ----------------------------------------------------------------------
# PAGE CONFIG
# ----------------------------------------------------------------------
st.set_page_config(page_title="PGCB Demand Forecast Dashboard", page_icon="⚡", layout="wide")

DATA_DIR = Path(__file__).parent

REQUIRED_FILES = [
    "pgcb_dashboard_data.csv",
    "pgcb_dashboard_data_daily.csv",
    "pgcb_forecast_results.csv",
    "pgcb_model_metrics.csv",
    "pgcb_meta.json",
]


# ----------------------------------------------------------------------
# LOAD DATA (cached so the app stays fast when you move sliders)
# ----------------------------------------------------------------------
@st.cache_data
def load_data():
    hourly = pd.read_csv(DATA_DIR / "pgcb_dashboard_data.csv", parse_dates=["timestamp"])
    daily = pd.read_csv(DATA_DIR / "pgcb_dashboard_data_daily.csv", parse_dates=["timestamp"])
    forecast = pd.read_csv(DATA_DIR / "pgcb_forecast_results.csv", parse_dates=["timestamp"])
    metrics = pd.read_csv(DATA_DIR / "pgcb_model_metrics.csv")
    with open(DATA_DIR / "pgcb_meta.json") as f:
        meta = json.load(f)
    return hourly, daily, forecast, metrics, meta


missing = [f for f in REQUIRED_FILES if not (DATA_DIR / f).exists()]
if missing:
    st.error(
        "Missing required file(s) in this folder:\n\n"
        + "\n".join(f"- {m}" for m in missing)
        + "\n\nMake sure all 5 exported files from the Colab notebook are "
        "in the same folder as streamlit_app.py (or the same GitHub repo)."
    )
    st.stop()

hourly_df, daily_df, forecast_df, metrics_df, meta = load_data()

DATA_START = pd.to_datetime(meta["data_start"]).date()
DATA_END = pd.to_datetime(meta["data_end"]).date()
BEST_MODEL = meta.get("best_model", metrics_df.loc[metrics_df["MAE"].idxmin(), "model"])

FORECAST_START = forecast_df["timestamp"].min().date()
FORECAST_END = forecast_df["timestamp"].max().date()

MODEL_PRED_COL = {
    "Random Forest": "rf_pred",
    "XGBoost": "xgb_pred",
    "LSTM": "lstm_pred",
    f"Best Model ({BEST_MODEL})": "best_model_pred",
}
# Only keep models that actually exist as columns
MODEL_PRED_COL = {k: v for k, v in MODEL_PRED_COL.items() if v in forecast_df.columns}

DEMAND_COL = "demand_mw"
SOURCE_COLS = [c for c in ["gas", "liquid_fuel", "coal", "hydro", "solar", "wind",
                            "india_bheramara_hvdc", "india_tripura", "india_adani", "nepal"]
               if c in hourly_df.columns]

# ----------------------------------------------------------------------
# SIDEBAR
# ----------------------------------------------------------------------
st.sidebar.title("⚡ PGCB Dashboard")
st.sidebar.caption(f"Full data range: **{DATA_START} → {DATA_END}**")
st.sidebar.caption(f"Test/forecast window: **{FORECAST_START} → {FORECAST_END}**")

page = st.sidebar.radio(
    "Go to",
    ["📈 Historical Overview", "🔮 Forecast Explorer", "🧪 EDA", "🏆 Model Comparison"],
)

st.sidebar.markdown("---")
st.sidebar.markdown("Built for the DIU / BEPRC AI & Web RA task.")

# ----------------------------------------------------------------------
# HELPER: summary panel
# ----------------------------------------------------------------------
def summary_panel(df, value_col=DEMAND_COL):
    c1, c2, c3, c4 = st.columns(4)
    latest = df[value_col].iloc[-1] if len(df) else np.nan
    c1.metric("Latest value (MW)", f"{latest:,.0f}")
    c2.metric("Peak (MW)", f"{df[value_col].max():,.0f}")
    c3.metric("Average (MW)", f"{df[value_col].mean():,.0f}")
    c4.metric("Minimum (MW)", f"{df[value_col].min():,.0f}")


# =======================================================================
# PAGE 1 — HISTORICAL OVERVIEW
# =======================================================================
if page == "📈 Historical Overview":
    st.title("📈 Historical Demand — Full History")
    st.caption("Uses the daily-aggregated file so 10 years render instantly. "
               "Pick a date range below to zoom in (switches to hourly data automatically).")

    date_range = st.date_input(
        "Date range",
        value=(DATA_START, DATA_END),
        min_value=DATA_START,
        max_value=DATA_END,
        key="overview_dates",
    )
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_date, end_date = date_range
    else:
        start_date, end_date = DATA_START, DATA_END

    span_days = (end_date - start_date).days
    # zoom logic: >120 days -> use daily file (fast); else -> hourly (detail)
    if span_days > 120:
        plot_df = daily_df[(daily_df["timestamp"].dt.date >= start_date) &
                            (daily_df["timestamp"].dt.date <= end_date)]
        granularity = "daily"
    else:
        plot_df = hourly_df[(hourly_df["timestamp"].dt.date >= start_date) &
                             (hourly_df["timestamp"].dt.date <= end_date)]
        granularity = "hourly"

    st.caption(f"Showing **{granularity}** resolution — {len(plot_df):,} points")

    summary_panel(plot_df)

    fig = px.line(plot_df, x="timestamp", y=DEMAND_COL,
                   title=f"Demand (MW) — {start_date} to {end_date}")
    fig.update_layout(height=480, yaxis_title="Demand (MW)", xaxis_title="Date")
    st.plotly_chart(fig, use_container_width=True)

    if SOURCE_COLS:
        with st.expander("Show generation mix over this period"):
            mix_df = plot_df.melt(id_vars="timestamp", value_vars=SOURCE_COLS,
                                   var_name="source", value_name="MW")
            fig_mix = px.area(mix_df, x="timestamp", y="MW", color="source",
                               title="Generation mix by source (MW)")
            fig_mix.update_layout(height=450)
            st.plotly_chart(fig_mix, use_container_width=True)


# =======================================================================
# PAGE 2 — FORECAST EXPLORER
# =======================================================================
elif page == "🔮 Forecast Explorer":
    st.title("🔮 Forecast vs. Actual (Test Period)")
    st.caption(
        f"The models were only evaluated on the held-out test window "
        f"({FORECAST_START} → {FORECAST_END}). Pick a sub-range inside it "
        f"and a model to inspect."
    )

    col_a, col_b = st.columns([2, 1])
    with col_a:
        f_date_range = st.date_input(
            "Date range (within test window)",
            value=(FORECAST_START, FORECAST_END),
            min_value=FORECAST_START,
            max_value=FORECAST_END,
            key="forecast_dates",
        )
    with col_b:
        model_label = st.selectbox("Model", list(MODEL_PRED_COL.keys()),
                                    index=len(MODEL_PRED_COL) - 1)

    show_ci = st.checkbox("Show 90% confidence band", value=True)
    show_anomalies = st.checkbox("Show flagged anomalies", value=True)

    if isinstance(f_date_range, tuple) and len(f_date_range) == 2:
        f_start, f_end = f_date_range
    else:
        f_start, f_end = FORECAST_START, FORECAST_END

    fdf = forecast_df[(forecast_df["timestamp"].dt.date >= f_start) &
                       (forecast_df["timestamp"].dt.date <= f_end)]

    pred_col = MODEL_PRED_COL[model_label]

    # --- summary panel for this window/model ---
    mae = (fdf["actual"] - fdf[pred_col]).abs().mean()
    rmse = np.sqrt(((fdf["actual"] - fdf[pred_col]) ** 2).mean())
    mape = (((fdf["actual"] - fdf[pred_col]).abs() / fdf["actual"]).mean()) * 100
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Latest actual (MW)", f"{fdf['actual'].iloc[-1]:,.0f}" if len(fdf) else "—")
    c2.metric("MAE (this range)", f"{mae:,.1f}")
    c3.metric("RMSE (this range)", f"{rmse:,.1f}")
    c4.metric("MAPE (this range)", f"{mape:,.2f}%")

    fig = go.Figure()
    if show_ci and {"lower_90", "upper_90"}.issubset(fdf.columns):
        fig.add_trace(go.Scatter(x=fdf["timestamp"], y=fdf["upper_90"],
                                  line=dict(width=0), showlegend=False))
        fig.add_trace(go.Scatter(x=fdf["timestamp"], y=fdf["lower_90"],
                                  fill="tonexty", fillcolor="rgba(44,160,44,0.15)",
                                  line=dict(width=0), name="90% Confidence Band"))
    fig.add_trace(go.Scatter(x=fdf["timestamp"], y=fdf["actual"],
                              name="Actual", line=dict(color="#1f77b4")))
    fig.add_trace(go.Scatter(x=fdf["timestamp"], y=fdf[pred_col],
                              name=f"{model_label} Forecast",
                              line=dict(color="#2ca02c", dash="dash")))
    if show_anomalies and "is_anomaly" in fdf.columns:
        anom = fdf[fdf["is_anomaly"]]
        fig.add_trace(go.Scatter(x=anom["timestamp"], y=anom["actual"], mode="markers",
                                  marker=dict(color="red", size=10, symbol="x"),
                                  name=f"Anomaly ({len(anom)})"))
    fig.update_layout(title=f"Actual vs {model_label} — {f_start} to {f_end}",
                       yaxis_title="Demand (MW)", height=550,
                       legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("Show underlying data table"):
        st.dataframe(fdf, use_container_width=True)


# =======================================================================
# PAGE 3 — EDA
# =======================================================================
elif page == "🧪 EDA":
    st.title("🧪 Exploratory Data Analysis")

    eda_range = st.date_input(
        "Date range for EDA plots",
        value=(DATA_START, DATA_END),
        min_value=DATA_START,
        max_value=DATA_END,
        key="eda_dates",
    )
    if isinstance(eda_range, tuple) and len(eda_range) == 2:
        e_start, e_end = eda_range
    else:
        e_start, e_end = DATA_START, DATA_END

    edf = hourly_df[(hourly_df["timestamp"].dt.date >= e_start) &
                     (hourly_df["timestamp"].dt.date <= e_end)]

    tab1, tab2, tab3 = st.tabs(["Distribution", "Daily/Hourly Pattern", "Correlation"])

    with tab1:
        fig_dist = px.histogram(edf, x=DEMAND_COL, nbins=60,
                                 title="Distribution of Hourly Demand (MW)")
        st.plotly_chart(fig_dist, use_container_width=True)

    with tab2:
        hourly_pattern = edf.groupby(edf["timestamp"].dt.hour)[DEMAND_COL].mean()
        fig_hourly = px.line(hourly_pattern, title="Average Demand by Hour of Day",
                              labels={"index": "Hour", "value": "Avg Demand (MW)"})
        st.plotly_chart(fig_hourly, use_container_width=True)

        dow_pattern = edf.groupby(edf["timestamp"].dt.dayofweek)[DEMAND_COL].mean()
        dow_pattern.index = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][:len(dow_pattern)]
        fig_dow = px.bar(dow_pattern, title="Average Demand by Day of Week",
                          labels={"index": "Day", "value": "Avg Demand (MW)"})
        st.plotly_chart(fig_dow, use_container_width=True)

    with tab3:
        corr_cols = [c for c in [DEMAND_COL, "load_shedding"] + SOURCE_COLS if c in edf.columns]
        corr = edf[corr_cols].corr()
        fig_corr = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r",
                              title="Correlation Matrix — Demand, Loadshedding, Generation Sources",
                              aspect="auto")
        fig_corr.update_layout(height=600)
        st.plotly_chart(fig_corr, use_container_width=True)


# =======================================================================
# PAGE 4 — MODEL COMPARISON
# =======================================================================
elif page == "🏆 Model Comparison":
    st.title("🏆 Model Comparison")
    st.caption(f"Best model by MAE: **{BEST_MODEL}**")

    st.dataframe(metrics_df.style.highlight_min(subset=["MAE", "RMSE", "MAPE"], color="#c6f6d5"),
                 use_container_width=True)

    fig_bar = go.Figure()
    for m in ["MAE", "RMSE"]:
        fig_bar.add_trace(go.Bar(x=metrics_df["model"], y=metrics_df[m], name=m))
    fig_bar.update_layout(title="Model Comparison — Error Metrics (lower is better)",
                           barmode="group", height=450)
    st.plotly_chart(fig_bar, use_container_width=True)

    fig_mape = px.bar(metrics_df, x="model", y="MAPE", title="Model Comparison — MAPE (%)",
                       text_auto=".2f")
    fig_mape.update_layout(height=400)
    st.plotly_chart(fig_mape, use_container_width=True)
