# Deployment Guide — EcoSave AI

> Demo/MVP. Do not deploy publicly with real user data until authentication,
> authorisation, rate limiting, backups and security review are complete.

## 1. Static demo (GitHub Pages)
The dashboard is a single self-contained file:
`demo/index.html` — copy it to any static host (e.g. GitHub Pages).
Planned demo URL: https://gopi-1122.github.io/sakurthigopi.github.io/ecosave-ai/

## 2. Backend API (local)
```bash
pip install -r requirements.txt
uvicorn backend.app:app --reload
# Swagger docs: http://localhost:8000/docs
```

## 3. Docker
```bash
docker compose up --build
# API on :8000, PostgreSQL on :5432 (schema auto-loaded)
```
Change the demo database password before any non-local use.

## 4. ML pipeline
```bash
python ml/generate_data.py   # synthetic data (labelled as such)
python ml/train.py           # trains/compares models, writes metrics + model.json
python -m unittest discover -s tests -v
```
`ml/train.py` uses scikit-learn/XGBoost automatically if installed,
otherwise a pure-NumPy fallback (lstsq linear regression, from-scratch
random forest and gradient boosting).

## 5. CI
`.github/workflows/ci.yml` regenerates data, retrains models and runs the
unit tests on every push/PR.

## Production roadmap before real deployment
- JWT auth + role-based access control enforcement
- PostgreSQL persistence via SQLAlchemy + migrations (schema in `database/`)
- API rate limiting, structured logging, error monitoring
- Model versioning, drift monitoring, prediction intervals
- UK GDPR review, food-safety compliance review with FSA guidance
- Cloud deployment (container service) + automated backups
