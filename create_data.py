import pandas as pd
import numpy as np

np.random.seed(42)

# Generate 3 years of daily revenue data across 3 product lines
dates = pd.date_range(start="2022-01-01", end="2024-12-31", freq="D")
n = len(dates)

def generate_revenue(base, trend, seasonal_amp, noise_scale, dates):
    t = np.arange(n)
    # Upward trend
    trend_component = base + trend * t
    # Annual seasonality (peak in Q4, dip in Q1)
    seasonal = seasonal_amp * np.sin(2 * np.pi * (t - 60) / 365)
    # Weekly seasonality (lower on weekends)
    weekly = 0.05 * base * np.sin(2 * np.pi * t / 7)
    # Random noise
    noise = np.random.normal(0, noise_scale, n)
    revenue = trend_component + seasonal + weekly + noise
    return np.maximum(revenue, 0)

df = pd.DataFrame({
    "date": dates,
    "core_revenue":    generate_revenue(15000, 8,    3000, 800,  dates),
    "digital_revenue": generate_revenue(8000,  12,   1500, 500,  dates),
    "services_revenue":generate_revenue(5000,  5,    800,  300,  dates),
})

df["total_revenue"] = df["core_revenue"] + df["digital_revenue"] + df["services_revenue"]
df.to_csv("data/revenue_data.csv", index=False)
print(f"Generated {len(df)} rows")
print(df.tail())
