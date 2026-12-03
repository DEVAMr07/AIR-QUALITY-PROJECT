import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.statespace.sarimax import SARIMAX

st.set_page_config(
    page_title="Air Quality Analysis & Forecast (India)",
    page_icon="🌫️",
    layout="wide",
)

# Official CPCB AQI category colors and order
AQI_BUCKET_ORDER = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]
CPCB_COLORS = {
    "Good": "#00B050",
    "Satisfactory": "#92D050",
    "Moderate": "#FFFF00",
    "Poor": "#FF9900",
    "Very Poor": "#FF0000",
    "Severe": "#C00000",
}

DIWALI_DATES = [
    "2015-11-11", "2016-10-30", "2017-10-19",
    "2018-11-07", "2019-10-27", "2020-11-14",
]


def get_season(month: int) -> str:
    """Map calendar month (1-12) to Indian meteorological season."""
    if month in [12, 1, 2]:
        return "Winter"
    elif month in [3, 4, 5]:
        return "Summer"
    elif month in [6, 7, 8, 9]:
        return "Monsoon"
    return "Post-Monsoon"


def get_aqi_color(aqi_val: float) -> str:
    """Return official CPCB hex color for a given numeric AQI value."""
    if pd.isna(aqi_val):
        return "#808080"
    if aqi_val <= 50:
        return CPCB_COLORS["Good"]
    elif aqi_val <= 100:
        return CPCB_COLORS["Satisfactory"]
    elif aqi_val <= 200:
        return CPCB_COLORS["Moderate"]
    elif aqi_val <= 300:
        return CPCB_COLORS["Poor"]
    elif aqi_val <= 400:
        return CPCB_COLORS["Very Poor"]
    return CPCB_COLORS["Severe"]


@st.cache_data
def load_data() -> pd.DataFrame:
    """Load the cleaned Parquet dataset and add helper time columns."""
    data_path = Path(__file__).parent / "data" / "city_day_cleaned.parquet"
    df = pd.read_parquet(data_path)
    df["Date"] = pd.to_datetime(df["Date"])
    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["Season"] = df["Month"].apply(get_season)
    return df


@st.cache_data
def load_coverage() -> pd.DataFrame:
    """Load the per-city data coverage table."""
    cov_path = Path(__file__).parent / "data" / "city_coverage.csv"
    if cov_path.exists():
        return pd.read_csv(cov_path)
    return pd.DataFrame()


@st.cache_data
def run_city_forecast(df_city: pd.DataFrame, test_days: int = 30, future_days: int = 30):
    """Fit Prophet (with SARIMAX fallback) on a single city's daily AQI series."""
    sub = df_city.sort_values("Date").copy()
    full_idx = pd.date_range(sub["Date"].min(), sub["Date"].max(), freq="D")
    series = (
        sub.set_index("Date")["AQI"]
        .reindex(full_idx)
        .interpolate(method="linear", limit=7)
        .ffill()
        .bfill()
    )

    if len(series) <= test_days + 30:
        return None

    train = series.iloc[:-test_days]
    test = series.iloc[-test_days:]
    naive_yesterday = series.shift(1).iloc[-test_days:]

    model_used = "Prophet"
    try:
        from prophet import Prophet

        train_df = train.reset_index()
        train_df.columns = ["ds", "y"]
        m = Prophet(daily_seasonality=False, weekly_seasonality=True, yearly_seasonality=True)
        m.fit(train_df)
        fc_test = m.predict(m.make_future_dataframe(periods=test_days)).set_index("ds").loc[test.index]
        pred_test = fc_test["yhat"].clip(0, 500)
        ci_low = fc_test["yhat_lower"].clip(0, 500)
        ci_high = fc_test["yhat_upper"].clip(0, 500)

        full_df = series.reset_index()
        full_df.columns = ["ds", "y"]
        m_full = Prophet(daily_seasonality=False, weekly_seasonality=True, yearly_seasonality=True)
        m_full.fit(full_df)
        fc_next = m_full.predict(m_full.make_future_dataframe(periods=future_days)).tail(future_days).set_index("ds")
        pred_next = fc_next["yhat"].clip(0, 500)
        next_low = fc_next["yhat_lower"].clip(0, 500)
        next_high = fc_next["yhat_upper"].clip(0, 500)
    except Exception:
        model_used = "SARIMAX (1,1,1)x(1,0,1,7)"
        sarimax = SARIMAX(
            train,
            order=(1, 1, 1),
            seasonal_order=(1, 0, 1, 7),
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        res = sarimax.fit(disp=False)
        fc_obj = res.get_forecast(steps=test_days)
        pred_test = fc_obj.predicted_mean.clip(0, 500)
        ci_df = fc_obj.conf_int(alpha=0.05)
        ci_low = ci_df.iloc[:, 0].clip(0, 500)
        ci_high = ci_df.iloc[:, 1].clip(0, 500)

        sarimax_full = SARIMAX(
            series,
            order=(1, 1, 1),
            seasonal_order=(1, 0, 1, 7),
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        res_full = sarimax_full.fit(disp=False)
        fc_next_obj = res_full.get_forecast(steps=future_days)
        pred_next = fc_next_obj.predicted_mean.clip(0, 500)
        ci_next_df = fc_next_obj.conf_int(alpha=0.05)
        next_low = ci_next_df.iloc[:, 0].clip(0, 500)
        next_high = ci_next_df.iloc[:, 1].clip(0, 500)

    metrics = {
        "model_used": model_used,
        "mae": round(float(mean_absolute_error(test, pred_test)), 2),
        "rmse": round(float(np.sqrt(mean_squared_error(test, pred_test))), 2),
        "naive_mae": round(float(mean_absolute_error(test, naive_yesterday)), 2),
        "naive_rmse": round(float(np.sqrt(mean_squared_error(test, naive_yesterday))), 2),
    }

    return {
        "train": train,
        "test": test,
        "pred_test": pred_test,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "pred_next": pred_next,
        "next_low": next_low,
        "next_high": next_high,
        "metrics": metrics,
    }


df = load_data()
coverage_df = load_coverage()

# Sidebar controls
st.sidebar.title("Filters & Controls")
all_cities = sorted(df["City"].unique().tolist())
default_cities = [c for c in ["Delhi", "Mumbai", "Kolkata", "Bengaluru", "Ahmedabad"] if c in all_cities]

selected_cities = st.sidebar.multiselect(
    "Select Cities",
    options=all_cities,
    default=default_cities,
)

min_date = df["Date"].min().date()
max_date = df["Date"].max().date()
date_range = st.sidebar.slider(
    "Date Range",
    min_value=min_date,
    max_value=max_date,
    value=(min_date, max_date),
)

metric_options = ["AQI", "PM2.5", "PM10", "NO2", "NOx", "CO", "SO2", "O3", "NH3", "NO", "Benzene", "Toluene"]
selected_metric = st.sidebar.selectbox("Pollutant / Metric", options=metric_options, index=0)

st.title("Air Quality Analysis & Forecast for Indian Cities (2015–2020)")
st.caption("CPCB-based daily air quality data | Interactive analytics, seasonal patterns, Diwali & lockdown impact, and 30-day forecasting.")

if not selected_cities:
    st.warning("Please select at least one city from the sidebar to view charts and metrics.")
    st.stop()

if not coverage_df.empty:
    low_cov_selected = coverage_df[
        (coverage_df["City"].isin(selected_cities)) & (coverage_df["low_coverage"] == True)
    ]["City"].tolist()
    if low_cov_selected:
        st.warning(
            f"Low-coverage city warning: {', '.join(low_cov_selected)} "
            "(<50% days covered or <365 cleaned rows). Multi-year averages for these cities are less reliable."
        )

start_dt = pd.to_datetime(date_range[0])
end_dt = pd.to_datetime(date_range[1])

filtered = df[
    (df["City"].isin(selected_cities))
    & (df["Date"] >= start_dt)
    & (df["Date"] <= end_dt)
].copy()

if filtered.empty:
    st.warning("No records match the selected cities and date range. Please widen your filter.")
    st.stop()

tab_overview, tab_trends, tab_seasonal, tab_compare, tab_events, tab_forecast, tab_coverage = st.tabs([
    "Overview",
    "Trends",
    "Seasonal Heatmap",
    "City Comparison",
    "Diwali & Lockdown",
    "Forecast",
    "Data Coverage",
])

# (a) Overview
with tab_overview:
    col1, col2, col3, col4 = st.columns(4)
    avg_aqi = filtered["AQI"].mean()
    avg_pm25 = filtered["PM2.5"].mean()
    worst_row = filtered.groupby("City")["AQI"].mean().idxmax()
    best_row = filtered.groupby("City")["AQI"].mean().idxmin()

    col1.metric("Records Selected", f"{len(filtered):,}")
    col2.metric("Average AQI", f"{avg_aqi:.1f}")
    col3.metric("Average PM2.5", f"{avg_pm25:.1f} µg/m³" if pd.notna(avg_pm25) else "N/A")
    col4.metric("Most Polluted (Selection)", worst_row, f"Cleanest: {best_row}")

    st.info(
        "**Key Insights:**\n"
        "- **Particulate Matter Dominates:** PM2.5 and PM10 have the strongest correlation with AQI across Indian cities.\n"
        "- **Sharp Seasonal Cycle:** Pollution peaks in **Post-Monsoon (Oct–Nov)** and **Winter (Dec–Feb)**, especially in North India, and drops sharply during **Monsoon (Jun–Sep)**.\n"
        "- **Event Shocks:** Diwali fireworks trigger clear 3-day AQI spikes (notably in Delhi and Kolkata), while March–June 2020 saw widespread AQI drops during the COVID-19 lockdown."
    )

    bucket_counts = (
        filtered["AQI_Bucket"]
        .value_counts()
        .reindex(AQI_BUCKET_ORDER, fill_value=0)
        .reset_index()
    )
    bucket_counts.columns = ["AQI_Bucket", "Days"]
    fig_bucket = px.bar(
        bucket_counts,
        x="AQI_Bucket",
        y="Days",
        color="AQI_Bucket",
        color_discrete_map=CPCB_COLORS,
        title="Distribution of Days by Official CPCB AQI Category",
    )
    fig_bucket.update_layout(showlegend=False)
    st.plotly_chart(fig_bucket, use_container_width=True)

# (b) Trends
with tab_trends:
    st.subheader(f"Monthly Average {selected_metric} Trend")
    trend_df = (
        filtered.assign(YearMonth=filtered["Date"].dt.to_period("M").dt.to_timestamp())
        .groupby(["YearMonth", "City"], as_index=False)[selected_metric]
        .mean()
        .dropna(subset=[selected_metric])
    )
    if trend_df.empty:
        st.warning(f"No non-missing values for {selected_metric} in the current selection.")
    else:
        fig_trend = px.line(
            trend_df,
            x="YearMonth",
            y=selected_metric,
            color="City",
            markers=False,
            title=f"Monthly Mean {selected_metric} Over Time",
            labels={"YearMonth": "Month", selected_metric: selected_metric},
        )
        st.plotly_chart(fig_trend, use_container_width=True)

# (c) Seasonal Heatmap
with tab_seasonal:
    st.subheader(f"Seasonal Heatmap (Month x City) for {selected_metric}")
    hm_pivot = filtered.pivot_table(index="City", columns="Month", values=selected_metric, aggfunc="mean").round(1)
    if hm_pivot.empty:
        st.warning("Not enough data to build the seasonal heatmap.")
    else:
        fig_hm = px.imshow(
            hm_pivot,
            labels=dict(x="Month (1 = Jan, 12 = Dec)", y="City", color=selected_metric),
            color_continuous_scale="YlOrRd",
            text_auto=".0f",
            aspect="auto",
            title=f"Month x City Mean {selected_metric}",
        )
        st.plotly_chart(fig_hm, use_container_width=True)

# (d) City Comparison
with tab_compare:
    st.subheader(f"City Comparison by {selected_metric}")
    city_bar = (
        filtered.groupby("City", as_index=False)[selected_metric]
        .mean()
        .dropna(subset=[selected_metric])
        .sort_values(selected_metric, ascending=True)
    )
    if city_bar.empty:
        st.warning(f"No data available for {selected_metric}.")
    else:
        if selected_metric == "AQI":
            city_bar["CPCB_Color"] = city_bar["AQI"].apply(get_aqi_color)
            fig_bar = go.Figure(
                go.Bar(
                    x=city_bar["AQI"],
                    y=city_bar["City"],
                    orientation="h",
                    marker_color=city_bar["CPCB_Color"],
                    text=city_bar["AQI"].round(1),
                    textposition="outside",
                )
            )
            fig_bar.update_layout(title="Mean AQI by City (Colored by CPCB Category)", xaxis_title="Mean AQI", yaxis_title="City")
        else:
            fig_bar = px.bar(
                city_bar,
                x=selected_metric,
                y="City",
                orientation="h",
                title=f"Mean {selected_metric} by City",
                text_auto=".1f",
            )
        st.plotly_chart(fig_bar, use_container_width=True)

    st.subheader("Share of Days in Each CPCB AQI Category (%)")
    ctab = (pd.crosstab(filtered["City"], filtered["AQI_Bucket"], normalize="index") * 100).reindex(
        columns=AQI_BUCKET_ORDER, fill_value=0
    ).round(1)
    ctab_long = ctab.reset_index().melt(id_vars="City", var_name="AQI_Bucket", value_name="Share_Pct")
    fig_stack = px.bar(
        ctab_long,
        x="Share_Pct",
        y="City",
        color="AQI_Bucket",
        orientation="h",
        color_discrete_map=CPCB_COLORS,
        category_orders={"AQI_Bucket": AQI_BUCKET_ORDER},
        title="CPCB AQI Category Share per City (%)",
        labels={"Share_Pct": "Percentage of Days (%)"},
    )
    st.plotly_chart(fig_stack, use_container_width=True)

# (e) Diwali and Lockdown Effect
with tab_events:
    col_d, col_l = st.columns(2)

    with col_d:
        st.subheader("Diwali Effect (3 Days Before vs 3 Days After)")
        diwali_rows = []
        for d_str in DIWALI_DATES:
            d = pd.to_datetime(d_str)
            b_mask = (filtered["Date"] >= d - pd.Timedelta(days=3)) & (filtered["Date"] <= d - pd.Timedelta(days=1))
            a_mask = (filtered["Date"] >= d + pd.Timedelta(days=1)) & (filtered["Date"] <= d + pd.Timedelta(days=3))
            for city in selected_cities:
                cb = filtered[b_mask & (filtered["City"] == city)]
                ca = filtered[a_mask & (filtered["City"] == city)]
                if len(cb) > 0 and len(ca) > 0:
                    diwali_rows.append({"City": city, "Period": "3 Days Before", "AQI": cb["AQI"].mean()})
                    diwali_rows.append({"City": city, "Period": "3 Days After", "AQI": ca["AQI"].mean()})

        if diwali_rows:
            diwali_summary = pd.DataFrame(diwali_rows).groupby(["City", "Period"], as_index=False)["AQI"].mean().round(1)
            fig_diwali = px.bar(
                diwali_summary,
                x="City",
                y="AQI",
                color="Period",
                barmode="group",
                title="Mean AQI: 3 Days Before vs 3 Days After Diwali",
            )
            st.plotly_chart(fig_diwali, use_container_width=True)
        else:
            st.info("No Diwali window data available in the selected date range/cities.")

    with col_l:
        st.subheader("COVID Lockdown (Mar–Jun 2020 vs 2019)")
        m19 = (df["City"].isin(selected_cities)) & (df["Date"] >= "2019-03-01") & (df["Date"] <= "2019-06-30")
        m20 = (df["City"].isin(selected_cities)) & (df["Date"] >= "2020-03-01") & (df["Date"] <= "2020-06-30")
        s19 = df[m19].groupby("City")["AQI"].mean()
        s20 = df[m20].groupby("City")["AQI"].mean()
        lock_df = pd.DataFrame({"Mar-Jun 2019": s19, "Mar-Jun 2020": s20}).dropna().round(1)
        if not lock_df.empty:
            lock_long = lock_df.reset_index().melt(id_vars="City", var_name="Period", value_name="Mean_AQI")
            fig_lock = px.bar(
                lock_long,
                x="City",
                y="Mean_AQI",
                color="Period",
                barmode="group",
                title="Mean AQI: Mar–Jun 2019 vs Mar–Jun 2020",
            )
            st.plotly_chart(fig_lock, use_container_width=True)
        else:
            st.info("Insufficient 2019/2020 Mar–Jun data for the selected cities.")

# (f) Forecast
with tab_forecast:
    st.subheader("30-Day AQI Forecast")
    fc_city = st.selectbox("Choose City to Forecast", options=selected_cities, index=0)
    city_df = df[df["City"] == fc_city]
    fc_res = run_city_forecast(city_df, test_days=30, future_days=30)

    if fc_res is None:
        st.warning(f"{fc_city} does not have enough historical days to fit a 30-day forecast.")
    else:
        m = fc_res["metrics"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Model", m["model_used"])
        c2.metric("Test MAE", f"{m['mae']} (Naive: {m['naive_mae']})")
        c3.metric("Test RMSE", f"{m['rmse']} (Naive: {m['naive_rmse']})")
        c4.metric("Next 30d Mean Forecast", f"{fc_res['pred_next'].mean():.1f}")

        fig_fc = go.Figure()
        recent_train = fc_res["train"].iloc[-90:]
        fig_fc.add_trace(go.Scatter(x=recent_train.index, y=recent_train.values, name="Train (Last 90d)", line=dict(color="steelblue")))
        fig_fc.add_trace(go.Scatter(x=fc_res["test"].index, y=fc_res["test"].values, name="Actual (Test 30d)", line=dict(color="black", width=2)))
        fig_fc.add_trace(go.Scatter(x=fc_res["pred_test"].index, y=fc_res["pred_test"].values, name="Predicted (Test)", line=dict(color="darkorange", dash="dash")))
        fig_fc.add_trace(go.Scatter(x=fc_res["pred_next"].index, y=fc_res["pred_next"].values, name="Forecast (Next 30d)", line=dict(color="crimson", width=2)))
        fig_fc.add_trace(
            go.Scatter(
                x=list(fc_res["pred_next"].index) + list(fc_res["pred_next"].index[::-1]),
                y=list(fc_res["next_high"].values) + list(fc_res["next_low"].values[::-1]),
                fill="toself",
                fillcolor="rgba(220, 20, 60, 0.15)",
                line=dict(color="rgba(255,255,255,0)"),
                name="95% Confidence Interval",
            )
        )
        fig_fc.update_layout(title=f"{fc_city} Daily AQI Forecast", xaxis_title="Date", yaxis_title="AQI")
        st.plotly_chart(fig_fc, use_container_width=True)

# (g) Data Coverage
with tab_coverage:
    st.subheader("Per-City Data Coverage")
    if coverage_df.empty:
        st.info("Coverage file (data/city_coverage.csv) not found. Run 01_cleaning.ipynb to generate it.")
    else:
        st.dataframe(coverage_df, use_container_width=True)
        cov_sorted = coverage_df.sort_values("rows_after", ascending=True)
        fig_cov = px.bar(
            cov_sorted,
            x="rows_after",
            y="City",
            color="low_coverage",
            orientation="h",
            color_discrete_map={False: "steelblue", True: "coral"},
            title="Cleaned Row Count per City (Flagged = Low Coverage)",
            labels={"rows_after": "Rows After Cleaning", "low_coverage": "Low Coverage"},
        )
        st.plotly_chart(fig_cov, use_container_width=True)
