"""Predict, at the moment an order is placed, whether it will arrive late.

Two rules keep the evaluation honest:
1. Only features known at purchase time. Nothing about handling, carrier
   handoff, or delivery is used as an input.
2. Time-based split. Train on older orders, test on the most recent ones,
   the way the model would actually be used.

Track-record features (seller, route, whole network) are the easiest place to
leak the future. Each one only counts shipments that had already been
DELIVERED before the order was placed (see prior_rate and network_features).

One more trap: the data is a snapshot. Orders placed in the last weeks before
it was taken that ended up late were often still in transit, so they are
missing, and the most recent months look better than they really were. Orders
placed within CENSOR_BUFFER_DAYS of the snapshot are excluded from modeling.
"""
import json

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config

NUMERIC = ["distance_km", "freight_total", "price_total", "weight_kg", "n_items",
           "n_sellers", "promised_days", "purchase_month", "purchase_weekday",
           "seller_prior_shipments", "seller_prior_late_rate", "route_prior_late_rate",
           "network_late_rate_14d", "order_volume_7d"]
CATEGORICAL = ["customer_state", "seller_state", "is_intrastate"]
TARGET = "is_late"
SMOOTHING = 20           # pseudo-shipments that pull small sellers/routes toward the overall rate
CENSOR_BUFFER_DAYS = 45  # see module docstring


def prior_rate(df: pd.DataFrame, key: str, overall: float) -> pd.DataFrame:
    """For each order, the late rate of earlier shipments with the same key
    (seller or route), counting only shipments delivered before the purchase."""
    events = (df[[key, "order_delivered_customer_date", TARGET]]
              .sort_values("order_delivered_customer_date").copy())
    g = events.groupby(key)
    events["_n"] = g.cumcount() + 1
    events["_late"] = g[TARGET].cumsum()
    events = events.rename(columns={"order_delivered_customer_date": "_known_at"})

    merged = pd.merge_asof(
        df.sort_values("order_purchase_timestamp"),
        events[[key, "_known_at", "_n", "_late"]],
        left_on="order_purchase_timestamp", right_on="_known_at",
        by=key, direction="backward", allow_exact_matches=False)

    n, late = merged["_n"].fillna(0), merged["_late"].fillna(0)
    prefix = key.replace("_id", "")
    merged[f"{prefix}_prior_shipments"] = n
    merged[f"{prefix}_prior_late_rate"] = (late + SMOOTHING * overall) / (n + SMOOTHING)
    return merged.drop(columns=["_known_at", "_n", "_late"])


def network_features(df: pd.DataFrame) -> pd.DataFrame:
    """Network-wide conditions on the day before the order was placed:
    late share of shipments delivered in the previous 14 days (congestion), and
    orders placed in the previous 7 days (demand spikes like Black Friday)."""
    delivered_day = df["order_delivered_customer_date"].dt.normalize()
    daily = (df.assign(day=delivered_day).groupby("day")[TARGET].agg(["sum", "count"])
             .asfreq("D", fill_value=0))
    # shift(1): a day's own deliveries are not known until the day is over
    late_14 = daily["sum"].rolling(14, min_periods=1).sum().shift(1)
    n_14 = daily["count"].rolling(14, min_periods=1).sum().shift(1)
    late_rate = (late_14 / n_14.replace(0, np.nan))

    purchase_day = df["order_purchase_timestamp"].dt.normalize()
    volume = (purchase_day.value_counts().sort_index().asfreq("D", fill_value=0)
              .rolling(7, min_periods=1).sum().shift(1))

    df = df.copy()
    df["network_late_rate_14d"] = purchase_day.map(late_rate)
    df["order_volume_7d"] = purchase_day.map(volume)
    return df


def build_features(fact: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    df = fact.copy()
    df["seller_state"] = df["route_id"].str.split("->").str[0]
    df["is_intrastate"] = (df["seller_state"] == df["customer_state"]).astype(str)
    df["purchase_month"] = df["order_purchase_timestamp"].dt.month
    df["purchase_weekday"] = df["order_purchase_timestamp"].dt.dayofweek
    df[TARGET] = df[TARGET].astype(int)
    # The overall rate used for smoothing comes from the training period only
    overall = df.loc[df["order_purchase_timestamp"] < cutoff, TARGET].mean()
    df = prior_rate(df, "seller_id", overall)
    df = prior_rate(df, "route_id", overall)
    return network_features(df)


def _preprocessor(scale: bool) -> ColumnTransformer:
    steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scale", StandardScaler()))
    num = Pipeline(steps)
    return ColumnTransformer([
        ("num", num, NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50, sparse_output=False), CATEGORICAL),
    ])


def models() -> dict[str, Pipeline]:
    return {
        "logistic_regression": Pipeline([
            ("prep", _preprocessor(scale=True)),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
        ]),
        "gradient_boosting": Pipeline([
            ("prep", _preprocessor(scale=False)),
            ("clf", HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                                   class_weight="balanced", random_state=42)),
        ]),
    }


def top_decile_capture(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Share of all late orders found in the 10% of orders the model ranks riskiest."""
    k = max(1, int(len(scores) * 0.10))
    top = np.argsort(scores)[::-1][:k]
    return y_true[top].sum() / max(1, y_true.sum())


def evaluate_fold(fact: pd.DataFrame, cutoff: pd.Timestamp, end: pd.Timestamp):
    """Train on orders before `cutoff`, test on orders in [cutoff, end)."""
    df = build_features(fact, cutoff)   # features may use any delivery known at purchase time
    df = df[df["order_purchase_timestamp"] < end]
    train = df[df["order_purchase_timestamp"] < cutoff]
    # Skip the first 60 days of data, where every track record is still empty
    train = train[train["order_purchase_timestamp"]
                  >= train["order_purchase_timestamp"].min() + pd.Timedelta(days=60)]
    test = df[df["order_purchase_timestamp"] >= cutoff]
    X_train, y_train = train[NUMERIC + CATEGORICAL], train[TARGET].to_numpy()
    X_test, y_test = test[NUMERIC + CATEGORICAL], test[TARGET].to_numpy()

    fold = {
        "test_period": [str(cutoff.date()), str(end.date())],
        "train_rows": len(train), "test_rows": len(test),
        "test_late_rate": round(float(y_test.mean()), 4),
        "models": {},
    }
    fitted = {}
    for name, pipe in models().items():
        pipe.fit(X_train, y_train)
        p = pipe.predict_proba(X_test)[:, 1]
        fitted[name] = pipe
        fold["models"][name] = {
            "auc_pr": round(float(average_precision_score(y_test, p)), 4),
            "auc_pr_lift": round(float(average_precision_score(y_test, p) / y_test.mean()), 2),
            "auc_roc": round(float(roc_auc_score(y_test, p)), 4),
            "top_decile_capture": round(float(top_decile_capture(y_test, p)), 4),
        }
    return fold, fitted, test


def train_and_evaluate(fact: pd.DataFrame, n_folds: int = 3, test_months: int = 3) -> dict:
    """Rolling backtest: n_folds consecutive test windows, each trained on everything before it.

    One test window can flatter or punish a model by luck of the season, so the
    model is judged on several windows, ending at the censoring cutoff.
    """
    snapshot = fact["order_delivered_customer_date"].max()
    end = (snapshot - pd.Timedelta(days=CENSOR_BUFFER_DAYS)).normalize()

    windows = []
    for _ in range(n_folds):
        start = (end - pd.DateOffset(months=test_months)).normalize()
        windows.insert(0, (start, end))
        end = start

    folds, fitted, test = [], None, None
    for start, stop in windows:
        fold, fitted, test = evaluate_fold(fact, start, stop)
        folds.append(fold)

    names = list(folds[0]["models"])
    mean = {n: {k: round(float(np.mean([f["models"][n][k] for f in folds])), 4)
                for k in folds[0]["models"][n]} for n in names}
    best = max(names, key=lambda n: mean[n]["auc_pr_lift"])

    # Which inputs matter in the most recent fold: shuffle one column at a time
    # and see how much AUC-PR drops
    sample = test.sample(min(len(test), 5000), random_state=42)
    imp = permutation_importance(fitted[best], sample[NUMERIC + CATEGORICAL], sample[TARGET],
                                 scoring="average_precision", n_repeats=5, random_state=42)

    results = {
        "folds": folds,
        "mean_over_folds": mean,
        "best_model": best,
        "feature_importance_latest_fold": dict(sorted(
            {c: round(float(v), 4) for c, v in zip(NUMERIC + CATEGORICAL, imp.importances_mean)}.items(),
            key=lambda kv: -kv[1])),
    }
    config.REPORTS_DIR.mkdir(exist_ok=True)
    (config.REPORTS_DIR / "model_metrics.json").write_text(json.dumps(results, indent=2))
    return results
