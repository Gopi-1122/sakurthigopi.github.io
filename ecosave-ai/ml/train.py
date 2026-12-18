"""Train and compare demand-forecasting models for EcoSave AI.

Models compared on a hold-out TIME split (last 20% of dates):
  1. Linear Regression baseline
  2. Random Forest (bagged decision trees)
  3. Gradient Boosting (XGBoost-style)

Uses scikit-learn / XGBoost when available; otherwise falls back to a
pure NumPy implementation (linear regression via lstsq, CART decision
trees, bagging and gradient boosting written from scratch) so the
pipeline runs anywhere with only numpy + pandas.

Data is SYNTHETIC (see generate_data.py). Metrics are real measured
metrics on that synthetic hold-out set — not real-world performance.

Outputs:
  ml/model_metrics.json   - MAE / RMSE / MAPE / bias per model
  ml/model.json           - exported linear-model coefficients + feature
                            statistics used by the web demo simulator
  docs/model_evaluation.md
"""
from __future__ import annotations

import json
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
CATEGORIES = ["bakery", "sandwiches", "dairy", "produce", "ready_meals"]
NUMERIC = ["day_of_week", "month", "temperature_c", "rain_mm", "is_holiday",
           "promotion", "unit_price_gbp", "shelf_life_days",
           "lag_1_demand", "lag_7_demand", "rolling_7_mean"]
FEATURES = NUMERIC + [f"cat_{c}" for c in CATEGORIES] + [f"dow_{d}" for d in range(7)]


def featurise(df: pd.DataFrame) -> np.ndarray:
    cols = [df[c].astype(float).values for c in NUMERIC]
    for c in CATEGORIES:
        cols.append((df["category"] == c).astype(float).values)
    for d in range(7):
        cols.append((df["day_of_week"] == d).astype(float).values)
    return np.column_stack(cols)


def metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    err = pred - y
    return {
        "MAE": round(float(np.mean(np.abs(err))), 3),
        "RMSE": round(float(np.sqrt(np.mean(err ** 2))), 3),
        "MAPE_pct": round(float(np.mean(np.abs(err) / np.maximum(y, 1)) * 100), 2),
        "bias": round(float(np.mean(err)), 3),
    }


# --------------------------------------------------------------------------
# Pure-NumPy CART regression tree (fallback when sklearn is unavailable)
# --------------------------------------------------------------------------
class TreeNode:
    __slots__ = ("value", "feature", "threshold", "left", "right")
    def __init__(self, value):
        self.value = value; self.feature = -1; self.threshold = 0.0
        self.left = None; self.right = None


def _best_split(X, y, idx, features, min_leaf, rng):
    best = (np.inf, -1, 0.0)
    y_idx = y[idx]
    total = y_idx.sum(); total_sq = (y_idx ** 2).sum(); n = len(idx)
    for f in features:
        col = X[idx, f]
        thresholds = np.unique(np.quantile(col, np.linspace(0.1, 0.9, 9)))
        for t in thresholds:
            left = col <= t
            nl = int(left.sum()); nr = n - nl
            if nl < min_leaf or nr < min_leaf:
                continue
            sl = y_idx[left].sum(); sr = total - sl
            sse = total_sq - sl * sl / nl - sr * sr / nr
            if sse < best[0]:
                best = (sse, f, float(t))
    return best


def build_tree(X, y, idx, depth, max_depth, min_leaf, max_features, rng):
    node = TreeNode(float(y[idx].mean()))
    if depth >= max_depth or len(idx) < 2 * min_leaf or y[idx].std() < 1e-9:
        return node
    p = X.shape[1]
    feats = rng.choice(p, size=min(max_features, p), replace=False) if max_features else range(p)
    _, f, t = _best_split(X, y, idx, feats, min_leaf, rng)
    if f < 0:
        return node
    left_mask = X[idx, f] <= t
    if left_mask.sum() < min_leaf or (~left_mask).sum() < min_leaf:
        return node
    node.feature, node.threshold = f, t
    node.left = build_tree(X, y, idx[left_mask], depth + 1, max_depth, min_leaf, max_features, rng)
    node.right = build_tree(X, y, idx[~left_mask], depth + 1, max_depth, min_leaf, max_features, rng)
    return node


def tree_predict(node, X):
    out = np.empty(len(X))
    def rec(nd, idx):
        if nd.feature < 0 or len(idx) == 0:
            out[idx] = nd.value; return
        left = X[idx, nd.feature] <= nd.threshold
        rec(nd.left, idx[left]); rec(nd.right, idx[~left])
    rec(node, np.arange(len(X)))
    return out


class NumpyRandomForest:
    def __init__(self, n_trees=25, max_depth=7, min_leaf=15, seed=7):
        self.n_trees, self.max_depth, self.min_leaf, self.seed = n_trees, max_depth, min_leaf, seed
        self.trees = []
    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        n = len(X)
        for _ in range(self.n_trees):
            idx = rng.integers(0, n, size=min(n, 4500))
            self.trees.append(build_tree(X, y, idx, 0, self.max_depth, self.min_leaf, 9, rng))
        return self
    def predict(self, X):
        return np.mean([tree_predict(t, X) for t in self.trees], axis=0)


class NumpyGradientBoosting:
    """XGBoost-style gradient-boosted shallow trees, from scratch."""
    def __init__(self, n_trees=140, max_depth=3, min_leaf=20, lr=0.09, seed=11):
        self.n_trees, self.max_depth, self.min_leaf, self.lr, self.seed = n_trees, max_depth, min_leaf, lr, seed
        self.trees = []; self.init = 0.0
    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        self.init = float(y.mean())
        pred = np.full(len(y), self.init)
        for _ in range(self.n_trees):
            resid = y - pred
            idx = rng.choice(len(y), size=int(0.8 * len(y)), replace=False)
            tree = build_tree(X, resid, idx, 0, self.max_depth, self.min_leaf, None, rng)
            pred += self.lr * tree_predict(tree, X)
            self.trees.append(tree)
        return self
    def predict(self, X):
        pred = np.full(len(X), self.init)
        for t in self.trees:
            pred += self.lr * tree_predict(t, X)
        return pred


# --------------------------------------------------------------------------
def main():
    data_path = os.path.join(ROOT, "data", "synthetic_sales_full.csv")
    if not os.path.exists(data_path):
        from generate_data import generate
        df = generate()
        os.makedirs(os.path.dirname(data_path), exist_ok=True)
        df.to_csv(data_path, index=False)
    else:
        df = pd.read_csv(data_path)

    dates = sorted(df["date"].unique())
    cutoff = dates[int(len(dates) * 0.8)]
    train, test = df[df["date"] < cutoff], df[df["date"] >= cutoff]
    Xtr, ytr = featurise(train), train["demand_qty"].values.astype(float)
    Xte, yte = featurise(test), test["demand_qty"].values.astype(float)
    print(f"Train {len(train)} rows (<{cutoff}) | Test {len(test)} rows (>={cutoff})")

    mu, sd = Xtr.mean(axis=0), Xtr.std(axis=0) + 1e-9
    Xtr_s, Xte_s = (Xtr - mu) / sd, (Xte - mu) / sd

    results, backend = {}, "numpy-fallback"
    try:
        from sklearn.linear_model import LinearRegression
        from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
        backend = "scikit-learn"
        models = {
            "linear_regression": LinearRegression(),
            "random_forest": RandomForestRegressor(n_estimators=200, max_depth=10, n_jobs=-1, random_state=7),
            "gradient_boosting": GradientBoostingRegressor(n_estimators=250, max_depth=3, learning_rate=0.06, random_state=11),
        }
        try:
            from xgboost import XGBRegressor
            models["gradient_boosting"] = XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05)
            backend = "scikit-learn + XGBoost"
        except ImportError:
            pass
        preds = {}
        for name, model in models.items():
            X_fit = Xtr_s if name == "linear_regression" else Xtr
            X_pred = Xte_s if name == "linear_regression" else Xte
            model.fit(X_fit, ytr)
            preds[name] = np.maximum(0, model.predict(X_pred))
            results[name] = metrics(yte, preds[name])
        lin = models["linear_regression"]
        coef, intercept = lin.coef_.tolist(), float(lin.intercept_)
    except ImportError:
        # Linear regression via least squares
        A = np.column_stack([np.ones(len(Xtr_s)), Xtr_s])
        weights, *_ = np.linalg.lstsq(A, ytr, rcond=None)
        intercept, coef = float(weights[0]), weights[1:].tolist()
        pred_lin = np.maximum(0, intercept + Xte_s @ np.array(coef))
        results["linear_regression"] = metrics(yte, pred_lin)

        rf = NumpyRandomForest().fit(Xtr, ytr)
        results["random_forest"] = metrics(yte, np.maximum(0, rf.predict(Xte)))

        gb = NumpyGradientBoosting().fit(Xtr, ytr)
        pred_gb = np.maximum(0, gb.predict(Xte))
        results["gradient_boosting"] = metrics(yte, pred_gb)
        preds = {"linear_regression": pred_lin, "gradient_boosting": pred_gb}

    best = min(results, key=lambda k: results[k]["MAE"])
    print(f"Backend: {backend}")
    for name, m in results.items():
        print(f"{name:22s} MAE={m['MAE']:.2f} RMSE={m['RMSE']:.2f} MAPE={m['MAPE_pct']:.1f}% bias={m['bias']:+.2f}")
    print(f"Best by MAE: {best}")

    # Category base demand + typical lag values for the demo simulator
    cat_base = df.groupby("category")["demand_qty"].mean().round(1).to_dict()
    export = {
        "model_type": "linear_regression_export_for_demo",
        "note": "Coefficients exported for the browser demo simulator. "
                "Tree ensembles are evaluated in training; see model_metrics.json. "
                "Trained on SYNTHETIC data.",
        "features": FEATURES,
        "feature_means": mu.round(4).tolist(),
        "feature_stds": sd.round(4).tolist(),
        "coefficients": [round(float(c), 4) for c in coef],
        "intercept": round(intercept, 4),
        "categories": CATEGORIES,
        "category_mean_demand": cat_base,
        "best_model": best,
        "metrics": results,
    }
    with open(os.path.join(HERE, "model.json"), "w") as f:
        json.dump(export, f, indent=2)
    with open(os.path.join(HERE, "model_metrics.json"), "w") as f:
        json.dump({"backend": backend, "train_rows": len(train), "test_rows": len(test),
                   "cutoff_date": cutoff, "data": "synthetic", "models": results,
                   "best_model": best}, f, indent=2)

    # Predicted vs actual sample for the dashboard chart (last 14 test days, all products summed)
    chart = test.copy()
    chart["predicted"] = preds[best]
    daily = chart.groupby("date")[["demand_qty", "predicted"]].sum().tail(14)
    export["chart_predicted_vs_actual"] = [
        {"date": d, "actual": int(r.demand_qty), "predicted": round(float(r.predicted))}
        for d, r in daily.iterrows()
    ]
    with open(os.path.join(HERE, "model.json"), "w") as f:
        json.dump(export, f, indent=2)

    os.makedirs(os.path.join(ROOT, "docs"), exist_ok=True)
    rows = "\n".join(
        f"| {n.replace('_', ' ').title()} | {m['MAE']} | {m['RMSE']} | {m['MAPE_pct']}% | {m['bias']:+} |"
        for n, m in results.items())
    doc = f"""# Model Evaluation — EcoSave AI Demand Forecasting

> **Data disclaimer:** Trained and evaluated on **synthetic** data generated by
> `ml/generate_data.py` (fictional UK store, 10 products, 2 years daily).
> Metrics below are real measured results on that synthetic hold-out set.
> They do **not** represent real-world forecasting performance.

## Setup
- Backend used for this run: **{backend}**
- Train: {len(train)} rows (dates before {cutoff}) · Test: {len(test)} rows (dates from {cutoff})
- Split: chronological hold-out (last 20% of dates) — no future leakage; lag features only use past demand.
- Features: day of week, month, temperature, rain, holiday, promotion, price,
  shelf life, lag-1 / lag-7 demand, 7-day rolling mean, product category.
- Target: daily demand quantity per product.

## Results (hold-out test set)

| Model | MAE (units) | RMSE (units) | MAPE | Bias |
|---|---|---|---|---|
{rows}

**Selected model: {best.replace('_', ' ').title()}** (lowest MAE).

## Interpretation
- MAE is in units per product per day; compare it with typical daily demand
  per product (roughly 50–190 units in the synthetic data).
- Bias near zero means the model does not systematically over- or under-forecast,
  which matters because over-forecasting drives surplus and waste.
- Tree ensembles capture non-linear interactions (weekend × category,
  promotion × price) that the linear baseline cannot.
- The browser demo simulator uses the exported linear-model coefficients
  (`ml/model.json`) so predictions run client-side with no server; the
  backend API is where the selected ensemble would be served in production.

## Limitations
- Synthetic demand patterns are smoother than real retail data (no stockouts,
  no competitor effects, simplified weather/holiday effects).
- No prediction intervals yet; quantile regression is on the roadmap.
- Waste and surplus modules use transparent rules on top of forecasts —
  see `backend/core.py` — and never override food-safety eligibility.
"""
    with open(os.path.join(ROOT, "docs", "model_evaluation.md"), "w") as f:
        f.write(doc)
    print("Wrote ml/model.json, ml/model_metrics.json, docs/model_evaluation.md")


if __name__ == "__main__":
    main()
