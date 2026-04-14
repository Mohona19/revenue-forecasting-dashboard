# Revenue Forecasting Dashboard

**Interactive time series forecasting with scenario modeling, seasonality decomposition, and plain-language insights.**

> 🎬 **[Watch Live Demo]https://www.loom.com/share/e86bfdc76e36449fb51497bc9d24c98c** 🌐 **[Portfolio](https://tasmiaafroze.com/#projects)** · Built with Python, Prophet, Streamlit, and Plotly

---

## What it does

- Forecasts revenue 30–180 days into the future using Facebook Prophet
- Visualizes actuals vs. forecast with 95% confidence intervals
- Decomposes weekly and annual seasonality patterns
- Models three scenarios: Base Case, Optimistic (+15%), Pessimistic (-15%)
- Breaks down revenue mix across three product lines
- Generates plain-language insights automatically from forecast outputs

---

## Quick Start

**1. Install dependencies**
```bash
pip install -r requirements.txt
```

**2. Generate the dataset**
```bash
python create_data.py
```

**3. Run the app**
```bash
streamlit run app.py
```

App opens at `http://localhost:8501`

---

## Features

| Feature | Description |
|--------|-------------|
| **Forecast horizon** | Adjustable 30–180 days via sidebar slider |
| **Revenue streams** | Total, Core, Digital, Services |
| **Scenario modeling** | Base / Optimistic +15% / Pessimistic -15% |
| **Seasonality decomposition** | Weekly and annual patterns visualized separately |
| **Revenue mix** | Donut chart showing product line contribution |
| **KPI cards** | Last 30-day revenue, MoM change, forecast total, forecast vs actuals |
| **Plain-language insights** | 5 auto-generated business insights from forecast outputs |
| **Raw data toggle** | Optional data table view |

---

## Dataset

Synthetic daily revenue data generated programmatically:

| Column | Description |
|--------|-------------|
| date | Daily timestamps (2022–2024) |
| core_revenue | Core product line revenue |
| digital_revenue | Digital product line revenue |
| services_revenue | Services revenue |
| total_revenue | Sum of all product lines |

Dataset includes realistic upward trend, annual seasonality (Q4 peak, Q1 trough), weekly patterns, and random noise.

---

## Tech Stack

- **Forecasting:** Facebook Prophet (additive time series model)
- **Frontend:** Streamlit
- **Visualization:** Plotly (interactive charts)
- **Data:** pandas, numpy
- **Scenario modeling:** Custom multiplier applied to future forecast window

---

## How Prophet Works

Prophet decomposes the time series into:
- **Trend:** Piecewise linear growth with automatic changepoint detection
- **Yearly seasonality:** Fourier series capturing annual patterns
- **Weekly seasonality:** Day-of-week effects
- **Noise:** Residual unexplained variation

The 95% confidence interval reflects uncertainty in both the trend and seasonal components.

---

*Part of Tasmia Afroze's analytics & AI portfolio — [tasmiaafroze.com](https://tasmiaafroze.com)*
