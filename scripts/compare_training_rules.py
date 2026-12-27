"""What each way of choosing the training orders does to the backtest.

    PYTHONPATH=src python scripts/compare_training_rules.py [--db-url sqlite:///delivery.db]

Every rule gets the same orders, features, models and three test windows. Only
the answer to "which older orders may the model learn from?" changes. The first
rule is the one behind reports/model_metrics.json; the last is the one the
pipeline uses now. Writes reports/training_rules.json.
"""
import argparse
import json

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import average_precision_score

from dpp import config, load, model

BUFFER = pd.Timedelta(days=45)
SEEDS = range(10)


def placed_before(df, cutoff):
    return df["order_purchase_timestamp"] < cutoff


def delivered_before(df, cutoff):
    return placed_before(df, cutoff) & (df["order_delivered_customer_date"] < cutoff)


def placed_45_days_before(df, cutoff):
    return placed_before(df, cutoff - BUFFER)


RULES = {
    "placed before the cutoff (original)": placed_before,
    "delivered before the cutoff": delivered_before,
    "placed 45+ days before": placed_45_days_before,
    "placed 45+ days before and delivered": lambda df, c: placed_45_days_before(df, c) & delivered_before(df, c),
    "delivered, or promised date passed": lambda df, c: delivered_before(df, c) | model.known_at_cutoff(df, c),
    "promised date passed (corrected)": model.known_at_cutoff,
}
ORIGINAL, CORRECTED = list(RULES)[0], list(RULES)[-1]


def describe(fact, cutoff, rule):
    """What the rule lets in, judged by what could be known at the cutoff."""
    chosen = rule(fact, cutoff)
    known = delivered_before(fact, cutoff) | model.known_at_cutoff(fact, cutoff)
    recent = chosen & ~placed_45_days_before(fact, cutoff)
    return {
        "unknown_at_cutoff": int((chosen & ~known).sum()),
        "late_rate_last_45_days": round(float(fact.loc[recent, model.TARGET].mean()), 4) if recent.any() else None,
    }


def lift_intervals(test, fitted, draws=1000):
    """95% bootstrap interval of each model's lift. Whole days are resampled, because
    orders placed on the same day share the same conditions."""
    y = test[model.TARGET].to_numpy()
    scores = {m: pipe.predict_proba(test[model.NUMERIC + model.CATEGORICAL])[:, 1] for m, pipe in fitted.items()}
    day = test["order_purchase_timestamp"].dt.normalize().to_numpy()
    rows = [np.flatnonzero(day == d) for d in np.unique(day)]
    rng, lifts = np.random.default_rng(1), {m: [] for m in scores}
    for _ in range(draws):
        pick = np.concatenate([rows[i] for i in rng.integers(0, len(rows), len(rows))])
        for m, s in scores.items():
            lifts[m].append(average_precision_score(y[pick], s[pick]) / y[pick].mean())
    return {m: [round(float(v), 2) for v in np.percentile(x, [2.5, 97.5])] for m, x in lifts.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--db-url", default=config.db_url())
    args = parser.parse_args()

    fact = pd.read_sql("SELECT * FROM fact_shipment", load.get_engine(args.db_url),
                       parse_dates=["order_purchase_timestamp", "order_delivered_customer_date",
                                    "order_estimated_delivery_date"])
    out = {"scikit_learn": sklearn.__version__, "windows": []}
    for start, stop in model.backtest_windows(fact):
        window = {"test_period": [str(start.date()), str(stop.date())], "rules": {}, "lift_95_percent_interval": {}}
        for name, rule in RULES.items():
            fold, fitted, test = model.evaluate_fold(fact, start, stop, rule)
            if name in (ORIGINAL, CORRECTED):
                window["lift_95_percent_interval"][name] = lift_intervals(test, fitted)
            window["test_rows"], window["test_late_rate"] = fold["test_rows"], fold["test_late_rate"]
            window["rules"][name] = {"train_rows": fold["train_rows"], "train_late_rate": fold["train_late_rate"],
                                     **describe(fact, start, rule), **fold["models"]}
            print(window["test_period"][0], f"{name:38}", window["rules"][name], flush=True)

        # Same number of training orders as the corrected run, drawn at random from the
        # original ones. If the score holds up, the drop isn't about having fewer orders.
        size = window["rules"][CORRECTED]["train_rows"]
        first = fact["order_purchase_timestamp"].min() + pd.Timedelta(days=60)
        eligible = fact.index[placed_before(fact, start) & (fact["order_purchase_timestamp"] >= first)]
        early = fact.index[fact["order_purchase_timestamp"] < first]
        trimmed = []
        for seed in range(5):
            keep = set(fact.loc[np.random.default_rng(seed).choice(eligible, size, replace=False), "order_id"])
            keep |= set(fact.loc[early, "order_id"])
            fold, _, _ = model.evaluate_fold(
                fact, start, stop, lambda df, c: placed_before(df, c) & df["order_id"].isin(keep))
            trimmed.append({m: v["auc_pr_lift"] for m, v in fold["models"].items()})
        window["original_rule_trimmed_to_corrected_size"] = {
            m: round(float(np.mean([t[m] for t in trimmed])), 2) for m in trimmed[0]}

        window["gradient_boosting_lift_over_10_seeds"] = {}
        for name in (ORIGINAL, CORRECTED):
            runs = [model.evaluate_fold(fact, start, stop, RULES[name], seed=s)[0]
                    ["models"]["gradient_boosting"]["auc_pr_lift"] for s in SEEDS]
            window["gradient_boosting_lift_over_10_seeds"][name] = {
                "min": min(runs), "mean": round(float(np.mean(runs)), 2), "max": max(runs)}
        print({k: v for k, v in window.items() if k not in ("rules", "test_period")}, flush=True)
        out["windows"].append(window)

    path = config.REPORTS_DIR / "training_rules.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Written to {path}")


if __name__ == "__main__":
    main()
