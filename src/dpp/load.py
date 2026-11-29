"""Create the schema and load tables with SQLAlchemy.

Table definitions live here (not in raw SQL) so the same code creates the
schema on SQLite and SQL Server. Each run is a full refresh: drop, recreate,
load, rebuild views, and log the run in etl_runs.
"""
from pathlib import Path

import pandas as pd
from sqlalchemy import (Boolean, Column, Date, DateTime, Float, Integer, MetaData,
                        String, Table, create_engine, text)
from sqlalchemy.engine import Engine

metadata = MetaData()

dim_date = Table(
    "dim_date", metadata,
    Column("date_key", Integer, primary_key=True),
    Column("date", Date, nullable=False),
    Column("year", Integer), Column("quarter", Integer), Column("month", Integer),
    Column("month_name", String(3)), Column("weekday", String(3)), Column("is_weekend", Boolean),
)

dim_route = Table(
    "dim_route", metadata,
    Column("route_id", String(8), primary_key=True),
    Column("origin_state", String(2)), Column("dest_state", String(2)),
    Column("is_intrastate", Boolean),
)

dim_seller = Table(
    "dim_seller", metadata,
    Column("seller_id", String(32), primary_key=True),
    Column("zip_prefix", Integer), Column("city", String(64)), Column("state", String(2)),
)

fact_shipment = Table(
    "fact_shipment", metadata,
    Column("order_id", String(32), primary_key=True),
    Column("purchase_date_key", Integer, nullable=False),
    Column("route_id", String(8), nullable=False),
    Column("seller_id", String(32), nullable=False),
    Column("customer_state", String(2)),
    Column("order_purchase_timestamp", DateTime),
    Column("order_approved_at", DateTime),
    Column("order_delivered_carrier_date", DateTime),
    Column("order_delivered_customer_date", DateTime),
    Column("order_estimated_delivery_date", DateTime),
    Column("n_items", Integer), Column("n_sellers", Integer),
    Column("product_category", String(64)),
    Column("price_total", Float), Column("freight_total", Float), Column("weight_kg", Float),
    Column("distance_km", Float),
    Column("promised_days", Float), Column("transit_days", Float),
    Column("handling_days", Float), Column("last_mile_days", Float),
    Column("days_late", Integer), Column("is_late", Boolean),
    Column("review_score", Float),
)

dq_issues = Table(
    "dq_issues", metadata,
    Column("run_id", String(36), nullable=False),
    Column("order_id", String(32), nullable=False),
    Column("rule_name", String(40), nullable=False),
    Column("dq_action", String(48), nullable=False),
)

# etl_runs is never dropped, so it keeps a history of every run.
etl_runs = Table(
    "etl_runs", MetaData(),
    Column("run_id", String(36), primary_key=True),
    Column("started_at", DateTime), Column("finished_at", DateTime),
    Column("orders_in", Integer), Column("delivered_in", Integer),
    Column("rows_loaded", Integer), Column("rows_rejected", Integer), Column("rows_fixed", Integer),
    Column("status", String(16)),
)

VIEWS_SQL = Path(__file__).resolve().parents[2] / "sql" / "views.sql"


def get_engine(url: str) -> Engine:
    if url.startswith("mssql"):
        # Sends inserts in batches instead of one round trip per row
        return create_engine(url, fast_executemany=True)
    return create_engine(url)


def load(engine: Engine, tables: dict[str, pd.DataFrame]) -> None:
    drop_views(engine)
    metadata.drop_all(engine)
    metadata.create_all(engine)
    etl_runs.metadata.create_all(engine)
    # Dimensions first, then facts, then the issues log
    for name in ["dim_date", "dim_route", "dim_seller", "fact_shipment", "dq_issues"]:
        tables[name].to_sql(name, engine, if_exists="append", index=False, chunksize=5000)
    create_views(engine)


def _view_statements() -> list[str]:
    lines = [ln for ln in VIEWS_SQL.read_text().splitlines()
             if not ln.strip().startswith("--")]
    sql = "\n".join(lines)
    return [s.strip() for s in sql.split(";") if s.strip().upper().startswith("CREATE VIEW")]


def _view_names() -> list[str]:
    return [s.split()[2] for s in _view_statements()]


def drop_views(engine: Engine) -> None:
    with engine.begin() as conn:
        for name in _view_names():
            conn.execute(text(f"DROP VIEW IF EXISTS {name}"))


def create_views(engine: Engine) -> None:
    # One statement per execute: SQL Server requires CREATE VIEW to be alone in its batch
    with engine.begin() as conn:
        for stmt in _view_statements():
            conn.execute(text(stmt))


def log_run(engine: Engine, row: dict) -> None:
    with engine.begin() as conn:
        conn.execute(etl_runs.insert().values(**row))
