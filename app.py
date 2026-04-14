import streamlit as st
import pandas as pd
import numpy as np
from prophet import Prophet
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings("ignore")

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Revenue Forecasting Dashboard",
    page_icon="📈",
    layout="wide"
)

# ── Styling ───────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #f8f9fa; }
    .metric-card {
        background: white;
        border-radius: 10px;
        padding: 20px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        text-align: center;
    }
    .metric-value { font-size: 2rem; font-weight: 700; color: #0E6B7A; }
    .metric-label { font-size: 0.85rem; color: #666; margin-top: 4px; }
    .insight-box {
        background: #EAF6F8;
        border-left: 4px solid #0E6B7A;
        border-radius: 4px;
        padding: 14px 18px;
        margin: 8px 0;
        font-size: 0.95rem;
    }
    h1 { color: #0E6B7A; }
</style>
""", unsafe_allow_html=True)

# ── Load data ─────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("data/revenue_data.csv", parse_dates=["date"])
    return df

df = load_data()

# ── Sidebar controls ──────────────────────────────────────────────────────────
st.sidebar.image("https://img.icons8.com/color/96/combo-chart.png", width=60)
st.sidebar.title("Forecast Settings")

revenue_col = st.sidebar.selectbox(
    "Revenue Stream",
    ["total_revenue", "core_revenue", "digital_revenue", "services_revenue"],
    format_func=lambda x: x.replace("_", " ").title()
)

forecast_horizon = st.sidebar.slider(
    "Forecast Horizon (days)", 30, 180, 90, step=30,
    help="Number of days to forecast into the future"
)

scenario = st.sidebar.selectbox(
    "Scenario",
    ["Base Case", "Optimistic (+15%)", "Pessimistic (-15%)"],
    help="Apply a scenario multiplier to the forecast"
)

show_components = st.sidebar.checkbox("Show Seasonality Components", value=True)
show_raw = st.sidebar.checkbox("Show Raw Data Table", value=False)

scenario_multiplier = {"Base Case": 1.0, "Optimistic (+15%)": 1.15, "Pessimistic (-15%)": 0.85}[scenario]

# ── Header ────────────────────────────────────────────────────────────────────
st.title("📈 Revenue Forecasting Dashboard")
st.markdown(f"**Forecasting:** {revenue_col.replace('_', ' ').title()}  |  **Horizon:** {forecast_horizon} days  |  **Scenario:** {scenario}")
st.markdown("---")

# ── Fit Prophet model ─────────────────────────────────────────────────────────
@st.cache_data
def run_forecast(col, horizon):
    prophet_df = df[["date", col]].rename(columns={"date": "ds", col: "y"})
    m = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
        changepoint_prior_scale=0.05,
        seasonality_prior_scale=10,
        interval_width=0.95
    )
    m.fit(prophet_df)
    future = m.make_future_dataframe(periods=horizon)
    forecast = m.predict(future)
    return m, forecast, prophet_df

with st.spinner("Running forecast model..."):
    model, forecast, prophet_df = run_forecast(revenue_col, forecast_horizon)

# Apply scenario multiplier to future dates only
last_date = df["date"].max()
forecast_copy = forecast.copy()
future_mask = forecast_copy["ds"] > last_date
for col_f in ["yhat", "yhat_lower", "yhat_upper"]:
    forecast_copy.loc[future_mask, col_f] *= scenario_multiplier

# ── KPI cards ─────────────────────────────────────────────────────────────────
recent_30 = df[df["date"] >= df["date"].max() - pd.Timedelta(days=30)][revenue_col].sum()
prev_30   = df[(df["date"] >= df["date"].max() - pd.Timedelta(days=60)) &
               (df["date"] < df["date"].max() - pd.Timedelta(days=30))][revenue_col].sum()
pct_change = (recent_30 - prev_30) / prev_30 * 100

future_forecast = forecast_copy[forecast_copy["ds"] > last_date]
forecast_total  = future_forecast["yhat"].sum() * scenario_multiplier if scenario_multiplier != 1.0 else future_forecast["yhat"].sum()
# already applied above, so just sum
forecast_total  = future_forecast["yhat"].sum()

avg_daily_forecast = future_forecast["yhat"].mean()
last_actual        = df[revenue_col].iloc[-1]
forecast_vs_last   = (avg_daily_forecast - last_actual) / last_actual * 100

c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(f"""<div class="metric-card">
        <div class="metric-value">${recent_30/1e6:.2f}M</div>
        <div class="metric-label">Last 30 Days Revenue</div>
    </div>""", unsafe_allow_html=True)
with c2:
    arrow = "▲" if pct_change > 0 else "▼"
    color = "#2e7d32" if pct_change > 0 else "#c62828"
    st.markdown(f"""<div class="metric-card">
        <div class="metric-value" style="color:{color}">{arrow} {abs(pct_change):.1f}%</div>
        <div class="metric-label">MoM Change</div>
    </div>""", unsafe_allow_html=True)
with c3:
    st.markdown(f"""<div class="metric-card">
        <div class="metric-value">${forecast_total/1e6:.2f}M</div>
        <div class="metric-label">{forecast_horizon}-Day Forecast ({scenario})</div>
    </div>""", unsafe_allow_html=True)
with c4:
    arrow2 = "▲" if forecast_vs_last > 0 else "▼"
    color2 = "#2e7d32" if forecast_vs_last > 0 else "#c62828"
    st.markdown(f"""<div class="metric-card">
        <div class="metric-value" style="color:{color2}">{arrow2} {abs(forecast_vs_last):.1f}%</div>
        <div class="metric-label">Forecast vs Last Actual</div>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Main forecast chart ───────────────────────────────────────────────────────
st.subheader("Forecast with Confidence Intervals")

fig = go.Figure()

# Historical actuals
fig.add_trace(go.Scatter(
    x=prophet_df["ds"], y=prophet_df["y"],
    name="Actual Revenue",
    line=dict(color="#0E6B7A", width=1.5),
    opacity=0.7
))

# Fitted values (historical)
hist_forecast = forecast_copy[forecast_copy["ds"] <= last_date]
fig.add_trace(go.Scatter(
    x=hist_forecast["ds"], y=hist_forecast["yhat"],
    name="Model Fit",
    line=dict(color="#FF8C00", width=1.5, dash="dot"),
))

# Future forecast
fig.add_trace(go.Scatter(
    x=future_forecast["ds"], y=future_forecast["yhat"],
    name=f"Forecast ({scenario})",
    line=dict(color="#C0392B", width=2.5),
))

# Confidence interval
fig.add_trace(go.Scatter(
    x=pd.concat([future_forecast["ds"], future_forecast["ds"][::-1]]),
    y=pd.concat([future_forecast["yhat_upper"], future_forecast["yhat_lower"][::-1]]),
    fill="toself",
    fillcolor="rgba(192,57,43,0.12)",
    line=dict(color="rgba(255,255,255,0)"),
    name="95% Confidence Interval",
))

# Vertical line at forecast start
fig.add_trace(go.Scatter(
    x=[last_date, last_date],
    y=[prophet_df["y"].min(), prophet_df["y"].max() * 1.1],
    mode="lines",
    line=dict(color="#999", dash="dash", width=1.5),
    name="Forecast Start",
    showlegend=True
))

fig.update_layout(
    height=420,
    plot_bgcolor="white",
    paper_bgcolor="white",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    xaxis=dict(showgrid=True, gridcolor="#f0f0f0"),
    yaxis=dict(showgrid=True, gridcolor="#f0f0f0", tickprefix="$", tickformat=",.0f"),
    hovermode="x unified"
)
st.plotly_chart(fig, use_container_width=True)

# ── Seasonality components ────────────────────────────────────────────────────
if show_components:
    st.subheader("Seasonality Components")
    col_a, col_b = st.columns(2)

    with col_a:
        # Weekly seasonality
        weekly_data = forecast[["ds", "weekly"]].copy()
        weekly_data["day"] = weekly_data["ds"].dt.day_name()
        weekly_avg = weekly_data.groupby("day")["weekly"].mean().reindex(
            ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
        )
        fig_w = px.bar(
            x=weekly_avg.index, y=weekly_avg.values,
            labels={"x": "Day of Week", "y": "Revenue Effect ($)"},
            title="Weekly Seasonality Pattern",
            color=weekly_avg.values,
            color_continuous_scale=["#C0392B", "#F5CBA7", "#0E6B7A"]
        )
        fig_w.update_layout(height=300, showlegend=False,
                            plot_bgcolor="white", paper_bgcolor="white",
                            coloraxis_showscale=False)
        st.plotly_chart(fig_w, use_container_width=True)

    with col_b:
        # Annual seasonality — average by month
        forecast["month"] = forecast["ds"].dt.month
        monthly_avg = forecast.groupby("month")["yearly"].mean()
        month_names = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
        fig_m = px.bar(
            x=month_names, y=monthly_avg.values,
            labels={"x": "Month", "y": "Revenue Effect ($)"},
            title="Annual Seasonality Pattern",
            color=monthly_avg.values,
            color_continuous_scale=["#C0392B", "#F5CBA7", "#0E6B7A"]
        )
        fig_m.update_layout(height=300, showlegend=False,
                            plot_bgcolor="white", paper_bgcolor="white",
                            coloraxis_showscale=False)
        st.plotly_chart(fig_m, use_container_width=True)

# ── Revenue mix chart ─────────────────────────────────────────────────────────
st.subheader("Revenue Mix — Last 90 Days")
last_90 = df[df["date"] >= df["date"].max() - pd.Timedelta(days=90)]
mix = {
    "Core Revenue":     last_90["core_revenue"].sum(),
    "Digital Revenue":  last_90["digital_revenue"].sum(),
    "Services Revenue": last_90["services_revenue"].sum(),
}
fig_pie = px.pie(
    values=list(mix.values()), names=list(mix.keys()),
    color_discrete_sequence=["#0E6B7A", "#FF8C00", "#C0392B"],
    hole=0.4
)
fig_pie.update_layout(height=320, paper_bgcolor="white")
st.plotly_chart(fig_pie, use_container_width=True)

# ── AI-generated plain language insights ──────────────────────────────────────
st.subheader("📋 Key Insights")

trend_dir    = "upward" if forecast_vs_last > 0 else "downward"
peak_month   = month_names[monthly_avg.values.argmax()]
trough_month = month_names[monthly_avg.values.argmin()]
best_day     = weekly_avg.idxmax()
worst_day    = weekly_avg.idxmin()
upper_bound  = future_forecast["yhat_upper"].sum()
lower_bound  = future_forecast["yhat_lower"].sum()

insights = [
    f"📈 **Trend:** Revenue is on an {trend_dir} trajectory. The {forecast_horizon}-day forecast projects **${forecast_total/1e6:.2f}M** under the {scenario} scenario, representing a {abs(forecast_vs_last):.1f}% {'increase' if forecast_vs_last > 0 else 'decrease'} versus the most recent actuals.",
    f"📅 **Annual Seasonality:** Revenue peaks in **{peak_month}** and troughs in **{trough_month}** based on historical patterns. Plan inventory, staffing, and campaigns accordingly.",
    f"📆 **Weekly Pattern:** **{best_day}** is the strongest revenue day while **{worst_day}** is the weakest — useful for scheduling operational decisions and promotions.",
    f"⚠️ **Forecast Range:** Under the 95% confidence interval, the {forecast_horizon}-day revenue could range from **${lower_bound/1e6:.2f}M** (low) to **${upper_bound/1e6:.2f}M** (high). Plan for the full range in financial modeling.",
    f"🔄 **MoM Momentum:** Revenue {'grew' if pct_change > 0 else 'declined'} **{abs(pct_change):.1f}%** over the last 30 days versus the prior period — {'a positive signal heading into the forecast window' if pct_change > 0 else 'a headwind to monitor closely'}.",
]

for insight in insights:
    st.markdown(f'<div class="insight-box">{insight}</div>', unsafe_allow_html=True)

# ── Raw data table ────────────────────────────────────────────────────────────
if show_raw:
    st.subheader("Raw Data")
    st.dataframe(df.tail(60).sort_values("date", ascending=False), use_container_width=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("Built by **Tasmia Afroze** · [tasmiaafroze.com](https://tasmiaafroze.com) · [GitHub](https://github.com/Mohona19)")
