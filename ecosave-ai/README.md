# 🌿 EcoSave AI — Intelligent Food Waste Prediction & Redistribution Platform

**Predict demand. Prevent waste. Redistribute surplus food.**

EcoSave AI is an AI/ML platform that helps UK food businesses forecast daily
demand, detect surplus stock before it becomes waste, and intelligently match
eligible surplus food with charities and food banks — with food-safety rules
that are never overridden.

🔗 **Live demo:** https://gopi-1122.github.io/sakurthigopi.github.io/ecosave-ai/
👤 **Author:** Gopi Sakurthi — MSc Artificial Intelligence, University of the West of Scotland
💼 [LinkedIn](https://www.linkedin.com/in/gopi-sakurthi-a05999294) · [GitHub](https://github.com/Gopi-1122) · [Portfolio](https://gopi-1122.github.io/sakurthigopi.github.io/)

> ⚠️ **Honest status:** This is a working demo/MVP built on **synthetic data**.
> Model metrics are real measured results on that synthetic hold-out set.
> No real-world impact, savings or carbon reductions are claimed, and the
> system is not yet production-ready (auth, persistence and cloud deployment
> are on the roadmap below).

---

## The problem

Food businesses guess daily demand. Guess too high and shelves of bakery,
sandwiches and ready meals become waste — financial loss and unnecessary
disposal. At the same time, charities and food banks struggle to source
suitable donations. EcoSave AI connects both sides with predictive analytics
and automated, safety-checked surplus redistribution.

## What it does

| Module | How it works |
|---|---|
| **AI demand forecasting** | ML models predict daily demand per product from day-of-week, seasonality, weather, UK holidays, promotions, price and lag demand |
| **Surplus detection** | Stock vs predicted demand → surplus quantity, waste-risk level, £ value at risk, recommended actions |
| **Donation matching engine** | Scores charities by category need, capacity, distance, collection availability and storage — every match explained point by point |
| **Food-safety gate** | Past use-by, broken cold chain, opened chilled food or undeclared allergens ⇒ **never matched**, regardless of surplus |
| **Recommendation engine** | Discount, reduce production, donate, or dispose safely — each with reasoning, always subordinate to safety rules |
| **Enterprise dashboard** | KPIs, predicted-vs-actual chart, surplus alerts, live forecast simulator, role views (Retail / Restaurant / Charity / Admin) |

## Machine learning

Three models compared on a **chronological hold-out** (last 20% of dates,
1,460 test rows) over synthetic data (10 products, 5 categories, 2 years daily):

| Model | MAE | RMSE | MAPE | Bias |
|---|---|---|---|---|
| Linear Regression (baseline) | 13.03 | 16.90 | 13.2% | −0.71 |
| Random Forest | 12.60 | 16.59 | 13.6% | +1.80 |
| **Gradient Boosting (selected)** | **11.44** | **14.91** | **11.6%** | −0.96 |

MAE is units per product per day. Full methodology, limitations and
interpretation: [`docs/model_evaluation.md`](docs/model_evaluation.md).

`ml/train.py` uses scikit-learn/XGBoost when available and otherwise falls
back to a pure-NumPy implementation (least-squares linear regression,
from-scratch CART random forest and gradient boosting), so the pipeline runs
anywhere. Exported model coefficients (`ml/model.json`) power the browser
forecast simulator with no server needed.

## Architecture

```
ml/generate_data.py ──► data/ ──► ml/train.py ──► model.json + metrics
                                                      │
backend/core.py  (forecast · surplus · safety · matching · recommendations)
backend/app.py   (FastAPI REST API + Swagger/OpenAPI)
demo/index.html  (self-contained dashboard, no CDN dependencies)
database/schema.sql (PostgreSQL: orgs, users, inventory, donations, audit)
```

Diagram and design decisions: [`docs/architecture.md`](docs/architecture.md)

## API (FastAPI)

```
GET  /api/health
POST /api/forecast/predict
POST /api/surplus/detect
GET  /api/donations/matches
POST /api/donations/create
GET  /api/analytics/overview
```
Interactive Swagger docs at `/docs` when running.

## Run it

```bash
# ML pipeline + tests (numpy/pandas only)
python ml/generate_data.py
python ml/train.py
python -m unittest discover -s tests -v     # 17 tests

# Backend API
pip install -r requirements.txt
uvicorn backend.app:app --reload            # http://localhost:8000/docs

# Or Docker (API + PostgreSQL)
docker compose up --build

# Dashboard demo: just open demo/index.html in a browser
```

## Food safety & compliance

- **Use-by = safety date.** Food past its use-by date is never recommended
  for redistribution, following UK Food Standards Agency guidance.
- **Best-before = quality date.** Past best-before but within use-by may be
  donated with clear labelling.
- Cold-chain, opened-product and allergen-declaration checks are hard gates.
- Donation records support traceability (see `database/schema.sql`).
- Designed with UK GDPR data-minimisation in mind; no personal data in demo.

## Project structure

```
ecosave-ai/
├── demo/index.html            # enterprise dashboard + forecast simulator
├── ml/
│   ├── generate_data.py       # synthetic UK retail dataset generator
│   ├── train.py               # model training, comparison, export
│   ├── model.json             # exported coefficients for the demo
│   └── model_metrics.json     # measured hold-out metrics
├── backend/
│   ├── core.py                # pure-Python AI/business logic (tested)
│   ├── app.py                 # FastAPI REST API
│   └── Dockerfile
├── data/sample_sales.csv      # synthetic sample (500 rows)
├── database/schema.sql        # PostgreSQL schema
├── tests/test_core.py         # 17 unit tests
├── docs/                      # architecture, model evaluation, deployment
├── docker-compose.yml
└── .github/workflows/ci.yml   # data + training + tests on every push
```

## Roadmap

- [ ] JWT authentication + enforced role-based access control
- [ ] PostgreSQL persistence (SQLAlchemy + migrations), CSV inventory upload
- [ ] Prediction intervals (quantile regression), model drift monitoring
- [ ] Real open data (WRAP / UK open datasets) alongside synthetic data
- [ ] React + TypeScript frontend, cloud deployment, rate limiting, backups
- [ ] Charity notifications and collection tracking

## Licence

MIT — built as a portfolio project demonstrating applied AI/ML engineering:
data pipelines, model evaluation, explainable matching, food-safety-aware
system design, APIs, testing, Docker and CI.
