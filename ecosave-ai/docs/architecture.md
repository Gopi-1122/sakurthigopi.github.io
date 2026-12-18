# EcoSave AI — System Architecture

Demo/MVP architecture. The working core today: synthetic data pipeline →
ML training/evaluation → exported model → FastAPI backend logic (pure-Python
core, unit-tested) → self-contained dashboard demo. PostgreSQL schema,
Docker and CI are included for the production path; authentication,
multi-tenancy enforcement and cloud deployment are roadmap items, not
claimed as done.

```mermaid
flowchart LR
    subgraph Data
        GEN[ml/generate_data.py<br/>synthetic UK retail data]
        CSV[(data/sample_sales.csv)]
    end
    subgraph ML
        TRAIN[ml/train.py<br/>Linear vs Random Forest<br/>vs Gradient Boosting]
        METRICS[model_metrics.json]
        MODEL[model.json<br/>exported coefficients]
    end
    subgraph Backend
        CORE[backend/core.py<br/>forecast · surplus · safety<br/>matching · recommendations]
        API[backend/app.py<br/>FastAPI REST + Swagger]
        DB[(PostgreSQL<br/>database/schema.sql)]
    end
    subgraph Frontend
        DEMO[demo/index.html<br/>enterprise dashboard<br/>forecast simulator]
    end
    GEN --> CSV --> TRAIN --> METRICS
    TRAIN --> MODEL
    MODEL --> CORE --> API
    MODEL --> DEMO
    API -. production path .-> DB
    API --> DEMO
```

## Design decisions
- **Core logic is framework-free** (`backend/core.py`) so food-safety,
  matching and surplus rules are unit-tested without a web server.
- **Food safety is a hard gate**, not a score: past use-by, broken cold
  chain, opened chilled food or undeclared allergens ⇒ never matched.
- **Explainability everywhere**: match scores break down into points,
  recommendations carry reasoning, KPIs carry definitions, estimates are
  labelled as estimates.
- **Honest ML**: chronological hold-out split, three models compared,
  metrics reported on synthetic data with that disclaimer attached.
- **No CDN dependencies** in the demo: inline CSS/JS, hand-drawn canvas
  charts, exported model coefficients run client-side.

## Roles (designed; auth is roadmap)
Retail Manager · Restaurant · Charity/Food Bank · Platform Admin —
role-based access control enforced at the API layer in production.
