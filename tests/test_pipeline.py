import pandas as pd
import pytest

from dpp import load, model, quality, transform


def by_id(df):
    return df.set_index("order_id")


# ---------- transform ----------

def test_haversine_sao_paulo_to_rio():
    km = transform.haversine_km(-23.55, -46.63, -22.91, -43.17)
    assert 350 < km < 370          # about 360 km in a straight line


def test_only_delivered_orders_become_shipments(raw):
    shipments = transform.build_shipments(raw)
    assert "o_shipped" not in set(shipments["order_id"])


def test_arriving_on_promised_date_is_on_time(raw):
    s = by_id(transform.build_shipments(raw))
    assert s.loc["o_ontime", "days_late"] == 0
    assert not s.loc["o_ontime", "is_late"]


def test_late_order_days_late(raw):
    s = by_id(transform.build_shipments(raw))
    assert s.loc["o_late", "days_late"] == 3
    assert s.loc["o_late", "is_late"]


def test_geo_outside_brazil_is_ignored(raw):
    s = by_id(transform.build_shipments(raw))
    # If the bad point (in Spain) were averaged in, the distance would be thousands of km
    assert s.loc["o_ontime", "distance_km"] < 400


def test_route_and_weight(raw):
    s = by_id(transform.build_shipments(raw))
    assert s.loc["o_late", "route_id"] == "SP->RJ"
    assert s.loc["o_late", "weight_kg"] == 2.0


# ---------- quality ----------

def test_impossible_dates_are_rejected(raw):
    clean, issues = quality.apply_rules(transform.build_shipments(raw))
    assert "o_bad_dates" not in set(clean["order_id"])
    logged = issues[issues["order_id"] == "o_bad_dates"]
    assert (logged["dq_action"] == quality.REJECT).any()


def test_early_handoff_keeps_row_but_nulls_handling(raw):
    clean, issues = quality.apply_rules(transform.build_shipments(raw))
    row = by_id(clean).loc["o_early_handoff"]
    assert pd.isna(row["handling_days"])          # unreliable stage removed
    assert not pd.isna(row["days_late"])          # on-time measurement kept
    assert "carrier_before_approval" in set(issues["rule_name"])


def test_duplicate_orders_fail_loudly(raw):
    shipments = transform.build_shipments(raw)
    with pytest.raises(ValueError):
        quality.apply_rules(pd.concat([shipments, shipments.head(1)]))


# ---------- load + SQL views ----------

def test_load_and_views_on_sqlite(raw, tmp_path):
    clean, issues = quality.apply_rules(transform.build_shipments(raw))
    fact = clean[transform.FACT_COLUMNS]
    tables = transform.build_dimensions(fact, raw)
    tables["fact_shipment"] = fact
    tables["dq_issues"] = issues.assign(run_id="test")[["run_id", "order_id", "rule_name", "dq_action"]]

    engine = load.get_engine(f"sqlite:///{tmp_path / 't.db'}")
    load.load(engine, tables)
    load.load(engine, tables)     # a second run must not fail or duplicate rows

    assert pd.read_sql("SELECT COUNT(*) n FROM fact_shipment", engine)["n"][0] == 3
    route = pd.read_sql("SELECT * FROM vw_route_performance", engine)
    assert route.loc[0, "route_id"] == "SP->RJ"
    assert route.loc[0, "on_time_rate"] == pytest.approx(2 / 3)


# ---------- model features ----------

def test_seller_history_ignores_orders_not_yet_delivered():
    """Order B is placed after order A, but BEFORE A is delivered,
    so B must not know that A ended up late."""
    df = pd.DataFrame({
        "order_id": ["A", "B", "C"],
        "seller_id": ["s1", "s1", "s1"],
        "order_purchase_timestamp": pd.to_datetime(["2018-01-01", "2018-01-05", "2018-02-01"]),
        "order_delivered_customer_date": pd.to_datetime(["2018-01-20", "2018-01-25", "2018-02-10"]),
        "is_late": [1, 0, 0],
    })
    out = by_id(model.prior_rate(df, "seller_id", overall=0.0))
    assert out.loc["B", "seller_prior_shipments"] == 0      # A not delivered yet
    assert out.loc["C", "seller_prior_shipments"] == 2      # A and B both delivered by Feb 1
    assert out.loc["C", "seller_prior_late_rate"] == pytest.approx(1 / (2 + model.SMOOTHING))


def test_network_features_use_only_past_days():
    df = pd.DataFrame({
        "order_purchase_timestamp": pd.to_datetime(["2018-01-01", "2018-01-03", "2018-01-03"]),
        "order_delivered_customer_date": pd.to_datetime(["2018-01-02", "2018-01-03", "2018-01-04"]),
        "is_late": [1, 0, 0],
    })
    out = model.network_features(df)
    # On Jan 3 only the Jan 2 delivery is known (late), not same-day deliveries
    assert out.loc[1, "network_late_rate_14d"] == 1.0
    assert out.loc[1, "order_volume_7d"] == 1
