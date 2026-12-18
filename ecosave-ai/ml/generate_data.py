"""Generate a realistic SYNTHETIC UK food-retail dataset for EcoSave AI.

IMPORTANT: All data produced here is synthetic / simulated for demonstration
and model development. It is NOT real sales data and must never be presented
as real-world outcomes.

Generates ~2 years of daily records for 10 products across 5 categories
(bakery, sandwiches, dairy, produce, ready meals) for a fictional UK store,
with demand driven by day-of-week, seasonality, weather, UK public holidays,
promotions, price and autoregressive lag effects.
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd

RNG_SEED = 42

PRODUCTS = [
    # product_id, name, category, base_demand, unit_price_gbp, shelf_life_days
    ("P01", "White Sliced Loaf 800g", "bakery", 140, 1.10, 3),
    ("P02", "Croissants 4-pack", "bakery", 85, 1.85, 2),
    ("P03", "Chicken Sandwich", "sandwiches", 110, 3.20, 1),
    ("P04", "Cheese Ploughman Sandwich", "sandwiches", 75, 2.90, 1),
    ("P05", "Semi-Skimmed Milk 2L", "dairy", 180, 1.65, 7),
    ("P06", "Greek Yoghurt 500g", "dairy", 65, 2.10, 10),
    ("P07", "Bananas 1kg", "produce", 130, 0.95, 5),
    ("P08", "Mixed Salad Bowl", "produce", 55, 2.50, 2),
    ("P09", "Chicken Tikka Ready Meal", "ready_meals", 90, 3.75, 4),
    ("P10", "Vegetable Lasagne Ready Meal", "ready_meals", 60, 3.50, 4),
]

# Approximate England bank holidays (month, day) - simplified for synthetic data
HOLIDAYS = {(1, 1), (12, 25), (12, 26)}


def generate(start="2024-01-01", days=730, seed=RNG_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, periods=days, freq="D")
    rows = []
    for pid, name, cat, base, price0, shelf in PRODUCTS:
        demand_hist: list[float] = []
        for i, date in enumerate(dates):
            dow = date.dayofweek  # Mon=0
            month = date.month
            # Weather (synthetic, UK-like): temperature seasonal + noise, rain prob
            temp = 11 + 7 * np.sin(2 * np.pi * (date.dayofyear - 100) / 365) + rng.normal(0, 3)
            rain_mm = max(0.0, rng.gamma(1.2, 2.0) - 1.0)
            holiday = int((month, date.day) in HOLIDAYS)
            promotion = int(rng.random() < 0.12)
            price = round(price0 * (0.8 if promotion else 1.0) * rng.normal(1, 0.02), 2)

            dow_factor = [0.92, 0.90, 0.95, 1.0, 1.12, 1.35, 1.18][dow]
            season_factor = 1 + 0.12 * np.sin(2 * np.pi * (date.dayofyear - 80) / 365)
            if cat in ("sandwiches", "produce"):
                season_factor += 0.08 * np.sin(2 * np.pi * (date.dayofyear - 100) / 365)
            weather_factor = 1 + 0.004 * (temp - 11) - 0.006 * min(rain_mm, 10)
            promo_factor = 1.28 if promotion else 1.0
            holiday_factor = 0.55 if holiday else 1.0
            price_factor = (price0 / max(price, 0.1)) ** 0.35
            trend = 1 + 0.00012 * i

            expected = (base * dow_factor * season_factor * weather_factor
                        * promo_factor * holiday_factor * price_factor * trend)
            demand = max(0, int(round(rng.normal(expected, np.sqrt(expected) * 1.15))))

            lag1 = demand_hist[-1] if len(demand_hist) >= 1 else expected
            lag7 = demand_hist[-7] if len(demand_hist) >= 7 else expected
            rolling7 = float(np.mean(demand_hist[-7:])) if demand_hist else expected
            demand_hist.append(demand)

            # Naive store ordering: based on last week's demand + buffer -> surplus/waste
            order_basis = lag7 if len(demand_hist) > 7 else expected
            inventory = int(round(order_basis * rng.normal(1.08, 0.07)))
            unsold = max(0, inventory - demand)
            # Short shelf-life products waste a larger share of unsold stock
            waste_share = {1: 1.0, 2: 0.85, 3: 0.65, 4: 0.5, 5: 0.4, 7: 0.25, 10: 0.15}[shelf]
            waste = int(round(unsold * waste_share))

            rows.append({
                "date": date.date().isoformat(),
                "business_id": "B001",
                "product_id": pid,
                "product_name": name,
                "category": cat,
                "day_of_week": dow,
                "month": month,
                "temperature_c": round(float(temp), 1),
                "rain_mm": round(float(rain_mm), 1),
                "is_holiday": holiday,
                "promotion": promotion,
                "unit_price_gbp": price,
                "shelf_life_days": shelf,
                "lag_1_demand": lag1,
                "lag_7_demand": lag7,
                "rolling_7_mean": round(rolling7, 1),
                "inventory_qty": inventory,
                "demand_qty": demand,          # actual sales / demand (target)
                "waste_qty": waste,
                "data_source": "synthetic",
            })
    df = pd.DataFrame(rows).sort_values(["date", "product_id"]).reset_index(drop=True)
    return df


if __name__ == "__main__":
    df = generate()
    out_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    os.makedirs(out_dir, exist_ok=True)
    full = os.path.join(out_dir, "synthetic_sales_full.csv")
    sample = os.path.join(out_dir, "sample_sales.csv")
    df.to_csv(full, index=False)
    df.head(500).to_csv(sample, index=False)
    print(f"SYNTHETIC dataset: {len(df)} rows, {df['date'].min()} to {df['date'].max()}")
    print(f"Wrote {full} and sample {sample} (500 rows)")
    print(df.groupby("category")[["demand_qty", "waste_qty"]].mean().round(1))
