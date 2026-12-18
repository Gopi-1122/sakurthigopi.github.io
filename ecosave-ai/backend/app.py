"""EcoSave AI — FastAPI backend.

Run:  uvicorn backend.app:app --reload   (from repo root)
Docs: http://localhost:8000/docs  (Swagger / OpenAPI)

Demo/MVP: in-memory store, synthetic data, no production auth yet.
Core logic lives in backend/core.py (pure Python, unit-tested).
"""
from __future__ import annotations

from datetime import date, timedelta
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .core import (Charity, FoodItem, analytics_overview, detect_surplus,
                   match_charities, predict_demand, recommendations)

app = FastAPI(title="EcoSave AI API", version="0.1.0",
              description="Food demand forecasting, surplus detection and "
                          "charity donation matching (demo, synthetic data).")

# In-memory demo store (replace with PostgreSQL + SQLAlchemy in production)
DONATIONS: list[dict] = []
CHARITIES = [
    Charity("Hamilton Community Food Bank", ["bakery", "dairy", "produce"], 300, 2.1, True,
            ["ambient", "chilled", "frozen"]),
    Charity("Glasgow City Mission Kitchen", ["sandwiches", "ready_meals", "bakery"], 200, 18.0, True,
            ["ambient", "chilled"]),
    Charity("South Lanarkshire Pantry Network", ["produce", "dairy", "bakery"], 500, 5.4, False,
            ["ambient", "chilled", "frozen"]),
]


class ForecastRequest(BaseModel):
    category: str
    day_of_week: int = Field(ge=0, le=6)
    month: int = 6
    temperature_c: float = 15.0
    rain_mm: float = 0.0
    is_holiday: bool = False
    promotion: bool = False
    unit_price_gbp: float = 2.0
    lag_7_demand: Optional[float] = None


class ItemIn(BaseModel):
    name: str
    category: str
    quantity: int
    use_by: Optional[str] = None
    best_before: Optional[str] = None
    storage: str = "ambient"
    storage_ok: bool = True
    allergens: list[str] = []
    allergens_declared: bool = True
    opened: bool = False
    unit_price_gbp: float = 0.0
    predicted_demand: Optional[float] = None


class DonationIn(BaseModel):
    item: ItemIn
    charity_name: str


def _to_item(i: ItemIn) -> FoodItem:
    return FoodItem(**i.model_dump(exclude={"predicted_demand"}))


@app.get("/api/health")
def health():
    return {"status": "ok", "service": "ecosave-ai", "data": "synthetic-demo"}


@app.post("/api/forecast/predict")
def forecast(req: ForecastRequest):
    return predict_demand(**req.model_dump())


@app.post("/api/surplus/detect")
def surplus(items: list[ItemIn]):
    reports = []
    for i in items:
        demand = i.predicted_demand
        if demand is None:
            demand = predict_demand(i.category, date.today().weekday(),
                                    unit_price_gbp=i.unit_price_gbp or 2.0)["predicted_demand"]
        reports.append(detect_surplus(_to_item(i), demand))
    return {"surplus": reports, "recommendations": recommendations(reports)}


@app.get("/api/donations/matches")
def matches(name: str = "Chicken Sandwich", category: str = "sandwiches",
            quantity: int = 45, storage: str = "chilled"):
    item = FoodItem(name=name, category=category, quantity=quantity, storage=storage,
                    use_by=(date.today() + timedelta(days=1)).isoformat(),
                    allergens=["gluten", "egg"], allergens_declared=True)
    return {"item": name, "matches": match_charities(item, CHARITIES)}


@app.post("/api/donations/create")
def create_donation(req: DonationIn):
    item = _to_item(req.item)
    ranked = match_charities(item, CHARITIES)
    chosen = next((m for m in ranked if m["charity"] == req.charity_name), None)
    if not chosen or not chosen["eligible"]:
        raise HTTPException(422, "Donation not eligible (food-safety or matching rules). "
                                 + (ranked[0]["explanation"] if ranked else ""))
    record = {"id": len(DONATIONS) + 1, "item": req.item.name,
              "quantity": req.item.quantity, "charity": req.charity_name,
              "match_score": chosen["score"], "status": "pending_collection",
              "created": date.today().isoformat()}
    DONATIONS.append(record)
    return record


@app.get("/api/analytics/overview")
def overview():
    demo_items = [
        FoodItem("Chicken Sandwich", "sandwiches", 120, unit_price_gbp=3.20,
                 use_by=(date.today() + timedelta(days=1)).isoformat(), storage="chilled"),
        FoodItem("Croissants 4-pack", "bakery", 90, unit_price_gbp=1.85,
                 best_before=(date.today() + timedelta(days=1)).isoformat()),
        FoodItem("Semi-Skimmed Milk 2L", "dairy", 200, unit_price_gbp=1.65,
                 use_by=(date.today() + timedelta(days=4)).isoformat(), storage="chilled"),
    ]
    reports = [detect_surplus(i, predict_demand(i.category, date.today().weekday(),
                                               unit_price_gbp=i.unit_price_gbp)["predicted_demand"])
               for i in demo_items]
    return analytics_overview(reports, donations_completed=len(DONATIONS))
