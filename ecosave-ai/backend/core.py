"""EcoSave AI core logic — pure Python, no web framework required.

Modules:
  - Demand forecast (exported linear model from ml/model.json, with
    transparent heuristic fallback)
  - Surplus detection (stock vs predicted demand)
  - Food-safety eligibility (use-by date, storage, allergens) — unsafe
    food is NEVER eligible for redistribution, regardless of surplus
  - Donation matching engine (scored, with human-readable explanations)
  - Waste-risk estimation and recommendation engine (rules + predictions,
    always subordinate to food-safety rules)

All demo data is synthetic. Food-safety logic follows the spirit of UK
Food Standards Agency guidance: food past its use-by date must not be
redistributed; best-before is about quality, use-by is about safety.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from datetime import date, datetime

_MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "ml", "model.json")
_model_cache = None


def load_model():
    global _model_cache
    if _model_cache is None:
        try:
            with open(_MODEL_PATH) as f:
                _model_cache = json.load(f)
        except (OSError, json.JSONDecodeError):
            _model_cache = {}
    return _model_cache


# --------------------------------------------------------------------------
# Demand forecasting
# --------------------------------------------------------------------------
CATEGORY_BASE = {"bakery": 128, "sandwiches": 106, "dairy": 141,
                 "produce": 106, "ready_meals": 86}
DOW_FACTOR = [0.92, 0.90, 0.95, 1.00, 1.12, 1.35, 1.18]  # Mon..Sun


def predict_demand(category: str, day_of_week: int, month: int = 6,
                   temperature_c: float = 15.0, rain_mm: float = 0.0,
                   is_holiday: bool = False, promotion: bool = False,
                   unit_price_gbp: float = 2.0, shelf_life_days: int = 3,
                   lag_1_demand: float | None = None,
                   lag_7_demand: float | None = None,
                   rolling_7_mean: float | None = None) -> dict:
    """Predict daily demand for one product. Uses exported model
    coefficients when available, else a transparent heuristic."""
    base = CATEGORY_BASE.get(category, 100)
    lag1 = lag_1_demand if lag_1_demand is not None else base
    lag7 = lag_7_demand if lag_7_demand is not None else base * DOW_FACTOR[day_of_week]
    roll = rolling_7_mean if rolling_7_mean is not None else base

    model = load_model()
    if model.get("coefficients"):
        cats = model["categories"]
        feats = {
            "day_of_week": day_of_week, "month": month,
            "temperature_c": temperature_c, "rain_mm": rain_mm,
            "is_holiday": int(is_holiday), "promotion": int(promotion),
            "unit_price_gbp": unit_price_gbp, "shelf_life_days": shelf_life_days,
            "lag_1_demand": lag1, "lag_7_demand": lag7, "rolling_7_mean": roll,
        }
        for c in cats:
            feats[f"cat_{c}"] = int(category == c)
        for d in range(7):
            feats[f"dow_{d}"] = int(day_of_week == d)
        pred = model["intercept"]
        for name, coef, mu, sd in zip(model["features"], model["coefficients"],
                                      model["feature_means"], model["feature_stds"]):
            pred += coef * (feats.get(name, 0) - mu) / sd
        method = "exported_linear_model"
    else:
        pred = (base * DOW_FACTOR[day_of_week]
                * (1.28 if promotion else 1.0)
                * (0.55 if is_holiday else 1.0)
                * (1 + 0.004 * (temperature_c - 11) - 0.006 * min(rain_mm, 10)))
        pred = 0.6 * pred + 0.4 * lag7
        method = "heuristic_fallback"

    pred = max(0.0, pred)
    # Simple uncertainty band (~MAPE from evaluation); labelled as estimate.
    band = pred * 0.12
    return {
        "category": category,
        "predicted_demand": round(pred),
        "confidence_interval": [round(max(0, pred - band)), round(pred + band)],
        "method": method,
        "note": "Estimate from synthetic-data model; not a guarantee of sales.",
    }


# --------------------------------------------------------------------------
# Food safety eligibility — hard rules, never overridden
# --------------------------------------------------------------------------
@dataclass
class FoodItem:
    name: str
    category: str
    quantity: int
    use_by: str | None = None        # ISO date; safety date
    best_before: str | None = None   # ISO date; quality date
    storage: str = "ambient"         # ambient | chilled | frozen
    storage_ok: bool = True          # cold chain maintained?
    allergens: list = field(default_factory=list)
    allergens_declared: bool = True
    opened: bool = False
    unit_price_gbp: float = 0.0


def _parse_date(s):
    if not s:
        return None
    return datetime.strptime(s, "%Y-%m-%d").date()


def safety_eligibility(item: FoodItem, today: date | None = None) -> dict:
    """Return {'eligible': bool, 'reasons': [...]}. Unsafe => never matched."""
    today = today or date.today()
    reasons, eligible = [], True
    use_by = _parse_date(item.use_by)
    if use_by is not None and use_by < today:
        eligible = False
        reasons.append(f"Past use-by date ({item.use_by}) — must not be redistributed (UK FSA guidance).")
    if item.opened and item.storage in ("chilled", "frozen"):
        eligible = False
        reasons.append("Opened chilled/frozen product — not eligible for redistribution.")
    if item.storage in ("chilled", "frozen") and not item.storage_ok:
        eligible = False
        reasons.append("Cold chain not maintained for chilled/frozen food.")
    if item.allergens and not item.allergens_declared:
        eligible = False
        reasons.append("Allergens present but not declared — labelling required before donation.")
    if item.quantity <= 0:
        eligible = False
        reasons.append("No quantity available.")
    if eligible:
        bb = _parse_date(item.best_before)
        if bb is not None and bb < today:
            reasons.append("Past best-before (quality) date but within use-by — eligible with clear labelling.")
        else:
            reasons.append("Within date, storage and labelling checks passed.")
    return {"eligible": eligible, "reasons": reasons}


# --------------------------------------------------------------------------
# Surplus detection + waste risk
# --------------------------------------------------------------------------
def detect_surplus(item: FoodItem, predicted_demand: float,
                   today: date | None = None) -> dict:
    surplus = max(0, int(round(item.quantity - predicted_demand)))
    ratio = surplus / item.quantity if item.quantity else 0
    safety = safety_eligibility(item, today)
    if ratio >= 0.4:
        risk = "high"
    elif ratio >= 0.2:
        risk = "medium"
    elif surplus > 0:
        risk = "low"
    else:
        risk = "none"
    actions = []
    if surplus > 0:
        actions.append("Apply a discount before the use-by/best-before date to sell through stock.")
        actions.append("Reduce next production/order quantity for this product.")
        if safety["eligible"]:
            actions.append("Offer eligible surplus to a matched charity/food bank for collection today.")
        else:
            actions.append("Do NOT donate: " + safety["reasons"][0] + " Dispose of safely per food-waste guidance.")
    return {
        "product": item.name, "category": item.category,
        "stock": item.quantity, "predicted_demand": round(predicted_demand),
        "potential_surplus": surplus, "waste_risk": risk,
        "estimated_value_at_risk_gbp": round(surplus * item.unit_price_gbp, 2),
        "donation_eligible": safety["eligible"],
        "safety_reasons": safety["reasons"],
        "recommended_actions": actions,
    }


def waste_risk_score(inventory: int, predicted_demand: float,
                     days_to_use_by: int | None) -> dict:
    surplus_ratio = max(0.0, (inventory - predicted_demand) / max(inventory, 1))
    urgency = 1.0 if days_to_use_by is not None and days_to_use_by <= 1 else \
        0.6 if days_to_use_by is not None and days_to_use_by <= 3 else 0.3
    score = round(min(100, surplus_ratio * 70 + urgency * 30 * (1 if surplus_ratio > 0 else 0)))
    level = "high" if score >= 60 else "medium" if score >= 35 else "low"
    return {"score": score, "level": level,
            "explanation": f"Surplus ratio {surplus_ratio:.0%}, date urgency factor {urgency}."}


# --------------------------------------------------------------------------
# Donation matching engine
# --------------------------------------------------------------------------
@dataclass
class Charity:
    name: str
    categories_needed: list
    capacity_units: int
    distance_km: float
    collection_available_today: bool = True
    storage_capabilities: list = field(default_factory=lambda: ["ambient", "chilled"])
    allergen_restrictions: list = field(default_factory=list)


def match_charities(item: FoodItem, charities: list[Charity],
                    today: date | None = None) -> list[dict]:
    """Rank charities for a surplus item. Unsafe food matches nobody."""
    safety = safety_eligibility(item, today)
    if not safety["eligible"]:
        return [{"charity": None, "score": 0, "eligible": False,
                 "explanation": "Food is not eligible for redistribution: " + safety["reasons"][0]}]
    results = []
    for ch in charities:
        score, why = 0.0, []
        if item.category in ch.categories_needed:
            score += 35; why.append(f"needs {item.category} (+35)")
        else:
            why.append(f"does not list {item.category} as needed (+0)")
        if ch.capacity_units >= item.quantity:
            score += 25; why.append(f"capacity {ch.capacity_units} covers {item.quantity} units (+25)")
        elif ch.capacity_units > 0:
            part = 25 * ch.capacity_units / item.quantity
            score += part; why.append(f"partial capacity {ch.capacity_units}/{item.quantity} (+{part:.0f})")
        dist_pts = max(0.0, 20 - ch.distance_km * 1.5)
        score += dist_pts; why.append(f"{ch.distance_km} km away (+{dist_pts:.0f})")
        if ch.collection_available_today:
            score += 10; why.append("can collect today (+10)")
        if item.storage in ch.storage_capabilities:
            score += 10; why.append(f"has {item.storage} storage (+10)")
        else:
            why.append(f"no {item.storage} storage (+0)")
        blocked = [a for a in item.allergens if a in ch.allergen_restrictions]
        if blocked:
            score = 0
            why.append(f"BLOCKED: charity cannot accept allergens {blocked}")
        results.append({"charity": ch.name, "score": round(score), "eligible": score > 0,
                        "explanation": "; ".join(why)})
    return sorted(results, key=lambda r: r["score"], reverse=True)


# --------------------------------------------------------------------------
# Recommendation engine
# --------------------------------------------------------------------------
def recommendations(surplus_reports: list[dict]) -> list[dict]:
    recs = []
    for r in surplus_reports:
        if r["potential_surplus"] <= 0:
            continue
        if r["waste_risk"] == "high":
            recs.append({
                "priority": "high", "product": r["product"],
                "action": f"Reduce next order/production of {r['product']} — "
                          f"{r['potential_surplus']} units surplus predicted "
                          f"(£{r['estimated_value_at_risk_gbp']:.2f} at risk).",
                "reasoning": f"Stock {r['stock']} vs predicted demand {r['predicted_demand']}.",
            })
        if r["donation_eligible"] and r["potential_surplus"] >= 10:
            recs.append({
                "priority": "medium", "product": r["product"],
                "action": f"Offer {r['potential_surplus']} surplus {r['product']} to the top-matched charity today.",
                "reasoning": "Passed use-by, storage and allergen labelling checks.",
            })
        if not r["donation_eligible"]:
            recs.append({
                "priority": "high", "product": r["product"],
                "action": f"Do not redistribute {r['product']}; dispose of safely and review ordering.",
                "reasoning": r["safety_reasons"][0],
            })
    order = {"high": 0, "medium": 1, "low": 2}
    return sorted(recs, key=lambda x: order[x["priority"]])


def analytics_overview(surplus_reports: list[dict], donations_completed: int = 0,
                       kg_redistributed: float = 0.0) -> dict:
    """KPIs with explicit definitions. Estimates are labelled as estimates."""
    total_stock = sum(r["stock"] for r in surplus_reports)
    total_surplus = sum(r["potential_surplus"] for r in surplus_reports)
    value_at_risk = sum(r["estimated_value_at_risk_gbp"] for r in surplus_reports)
    return {
        "total_inventory_units": total_stock,
        "predicted_surplus_units": total_surplus,
        "estimated_value_at_risk_gbp": round(value_at_risk, 2),
        "donations_completed": donations_completed,
        "kg_redistributed_measured": kg_redistributed,
        "definitions": {
            "predicted_surplus_units": "sum of max(0, stock - predicted demand) per product",
            "estimated_value_at_risk_gbp": "surplus units x unit price (estimate, not measured saving)",
            "kg_redistributed_measured": "only counted when a donation collection is confirmed",
        },
        "data_note": "Demo figures from synthetic data.",
    }
