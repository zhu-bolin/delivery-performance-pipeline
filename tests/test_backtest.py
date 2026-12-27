"""The backtest may only learn from what was known when each test window starts.

These tests compare two versions of history that agree on everything up to the
cutoff and differ only afterwards. If a model trained at the cutoff comes out
different, it has seen the future.
"""
import numpy as np
import pandas as pd
import pytest

from dpp import model

DAY = pd.Timedelta(days=1)
CUTOFF = pd.Timestamp("2018-03-01")
END = pd.Timestamp("2018-06-01")


@pytest.fixture(scope="module")
def fact():
    """4,000 made-up orders over 330 days. About one in six is late, more often on the long route."""
    rng = np.random.default_rng(7)
    n = 4000
    purchase = (pd.Timestamp("2017-07-01") + pd.to_timedelta(np.sort(rng.integers(0, 330 * 86400, n)), unit="s"))
    promised_days = rng.integers(10, 40, n)
    long_route = rng.random(n) < 0.4
    late = rng.random(n) < np.where(long_route, 0.28, 0.08)
    promised = purchase.normalize() + pd.to_timedelta(promised_days, unit="D")
    # On-time orders arrive 0-9 days before the promised date, late ones 1-15 days after it
    delivered = promised + pd.to_timedelta(np.where(late, rng.integers(1, 16, n), -rng.integers(0, 10, n)), unit="D")
    return pd.DataFrame({
        "order_id": [f"o{i}" for i in range(n)],
        "seller_id": [f"s{i}" for i in rng.integers(0, 25, n)],
        "route_id": np.where(long_route, "SP->BA", "SP->SP"),
        "customer_state": np.where(long_route, "BA", "SP"),
        "order_purchase_timestamp": purchase,
        "order_delivered_customer_date": delivered + pd.Timedelta(hours=12),
        "order_estimated_delivery_date": promised,
        "n_items": rng.integers(1, 4, n), "n_sellers": 1,
        "price_total": rng.uniform(20, 300, n), "freight_total": rng.uniform(5, 60, n),
        "weight_kg": rng.uniform(0.1, 8, n), "distance_km": np.where(long_route, 1450.0, 60.0),
        "promised_days": promised_days.astype(float),
        "is_late": late,
    })


def with_other_ending(fact: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """The same history up to the cutoff. Every order still undecided at that moment
    (not delivered, promised date not passed) ends the other way."""
    promised = fact["order_estimated_delivery_date"]
    undecided = ((fact["order_purchase_timestamp"] < cutoff) & (promised >= cutoff)
                 & (fact["order_delivered_customer_date"] >= cutoff))
    assert undecided.sum() > 50
    other = fact.copy()
    was_late = fact["is_late"]
    other.loc[undecided & was_late, "order_delivered_customer_date"] = promised + pd.Timedelta(hours=12)
    other.loc[undecided & ~was_late, "order_delivered_customer_date"] = promised + 5 * DAY
    other.loc[undecided, "is_late"] = ~was_late
    return other


@pytest.mark.parametrize("name", ["logistic_regression", "gradient_boosting"])
def test_outcomes_decided_after_the_cutoff_cannot_change_the_model(fact, name):
    _, fitted, orders = model.evaluate_fold(fact, CUTOFF, END)
    _, refitted, _ = model.evaluate_fold(with_other_ending(fact, CUTOFF), CUTOFF, END)
    X = orders[model.NUMERIC + model.CATEGORICAL]
    np.testing.assert_allclose(refitted[name].predict_proba(X), fitted[name].predict_proba(X))


def test_a_late_order_is_not_left_out_for_being_late(fact):
    """Training on "delivered before the cutoff" passes the test above, but drops an
    overdue order for the very reason that it's late. Once the promised date has
    passed, the order counts whether or not it has turned up."""
    promise_passed = fact["order_estimated_delivery_date"] < CUTOFF
    overdue = fact["is_late"] & promise_passed
    still_missing = fact.copy()
    still_missing.loc[overdue, "order_delivered_customer_date"] = CUTOFF + 10 * DAY

    first = fact["order_purchase_timestamp"].min() + 60 * DAY
    expected = int((promise_passed & (fact["order_purchase_timestamp"] >= first)).sum())
    assert model.evaluate_fold(fact, CUTOFF, END)[0]["train_rows"] == expected
    assert model.evaluate_fold(still_missing, CUTOFF, END)[0]["train_rows"] == expected


def test_an_outcome_is_known_once_the_promised_day_is_over():
    orders = pd.DataFrame({
        "order_purchase_timestamp": pd.to_datetime(["2018-02-10", "2018-02-10", "2018-02-10", "2018-03-02"]),
        "order_estimated_delivery_date": pd.to_datetime(["2018-02-28", "2018-03-01", "2018-03-01", "2018-03-20"]),
        # overdue, on its last day, already delivered but promised for later, not placed yet
        "order_delivered_customer_date": pd.to_datetime(["2018-03-09", "2018-03-01", "2018-02-15", "2018-03-10"]),
    })
    assert model.known_at_cutoff(orders, CUTOFF).tolist() == [True, False, False, False]


def test_recent_training_orders_are_as_late_as_recent_orders_really_were(fact):
    """Among orders placed in the last 45 days, "delivered before the cutoff" keeps mostly
    punctual ones. The promised date doesn't pick by outcome."""
    recent = fact[(fact["order_purchase_timestamp"] < CUTOFF)
                  & (fact["order_purchase_timestamp"] >= CUTOFF - 45 * DAY)]
    really = recent["is_late"].mean()
    delivered = recent[recent["order_delivered_customer_date"] < CUTOFF]["is_late"].mean()
    ours = recent[model.known_at_cutoff(recent, CUTOFF)]["is_late"].mean()
    assert delivered < really - 0.04
    assert ours == pytest.approx(really, abs=0.04)


@pytest.mark.parametrize("moment", ["2017-11-20", "2018-02-01", "2018-04-15"])
def test_features_use_nothing_that_happened_after_the_purchase(fact, moment):
    """Rewrite every delivery from `moment` on and drop half of the later orders:
    no feature of an order placed before `moment` may move."""
    moment = pd.Timestamp(moment)
    rng = np.random.default_rng(1)
    placed_before = fact["order_purchase_timestamp"] < moment
    changed = fact[placed_before | (rng.random(len(fact)) < 0.5)].copy()
    later = changed["order_delivered_customer_date"] >= moment
    changed.loc[later, "order_delivered_customer_date"] = moment + 20 * DAY
    changed.loc[later, "is_late"] = rng.random(int(later.sum())) < 0.5

    columns = model.NUMERIC + model.CATEGORICAL
    ids = fact.loc[placed_before, "order_id"]

    def features(df):
        df = df.assign(is_late=df["is_late"].astype(int))
        for key in ("seller_id", "route_id"):
            df = model.prior_rate(df, key, overall=0.1)
        df = model.network_features(df)
        return df.set_index("order_id").loc[ids, [c for c in columns if c in df]]

    pd.testing.assert_frame_equal(features(changed), features(fact))
