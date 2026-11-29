"""Read the reporting views back from the database and write charts + findings.

Everything here comes from the SQL views, the same ones Power BI reads, so the
charts double as a check that the views return sensible numbers.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sqlalchemy.engine import Engine

from . import config

MIN_ROUTE_SHIPMENTS = 300


def _read(engine: Engine, view: str) -> pd.DataFrame:
    return pd.read_sql(f"SELECT * FROM {view}", engine)


def _style(ax, title):
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)


def make_report(engine: Engine) -> dict:
    out = config.REPORTS_DIR
    out.mkdir(exist_ok=True)

    monthly = _read(engine, "vw_monthly_performance").sort_values(["year", "month"])
    monthly = monthly[monthly["shipments"] >= 500]          # drop the thin first/last months
    monthly["period"] = pd.to_datetime(dict(year=monthly["year"], month=monthly["month"], day=1))

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(monthly["period"], monthly["on_time_rate"] * 100, marker="o", color="#2b5c8a")
    ax.set_ylabel("On-time %")
    ax.set_ylim(70, 100)   # zoomed in: the story is in the dips
    ax.annotate("Last month is partly censored:\nlate orders were still in transit",
                xy=(monthly["period"].iloc[-1], monthly["on_time_rate"].iloc[-1] * 100),
                xytext=(-60, -130), textcoords="offset points", fontsize=8,
                arrowprops=dict(arrowstyle="->", color="grey"), color="grey")
    _style(ax, "On-time delivery rate by purchase month")
    fig.tight_layout(); fig.savefig(out / "monthly_on_time.png", dpi=150); plt.close(fig)

    routes = _read(engine, "vw_route_performance")
    routes = routes[routes["shipments"] >= MIN_ROUTE_SHIPMENTS].sort_values("on_time_rate")
    worst = routes.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bars = ax.barh(worst["route_id"], worst["on_time_rate"] * 100, color="#c0504d")
    ax.bar_label(bars, labels=[f"{v:.0%}  ({n:,})" for v, n in zip(worst["on_time_rate"], worst["shipments"])],
                 padding=4, fontsize=8)
    ax.set_xlim(0, 110)
    ax.set_xlabel("On-time %  (shipments in parentheses)")
    _style(ax, f"10 least reliable routes (min {MIN_ROUTE_SHIPMENTS} shipments)")
    fig.tight_layout(); fig.savefig(out / "worst_routes.png", dpi=150); plt.close(fig)

    reviews = _read(engine, "vw_review_by_lateness").sort_values("lateness_bucket")
    reviews["label"] = reviews["lateness_bucket"].str.split(": ").str[1]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(reviews["label"], reviews["avg_review_score"], color="#2b5c8a")
    ax.set_ylim(1, 5)
    ax.set_ylabel("Avg review score (1-5)")
    _style(ax, "Customer review score by delivery lateness")
    fig.tight_layout(); fig.savefig(out / "reviews_by_lateness.png", dpi=150); plt.close(fig)

    breakdown = _read(engine, "vw_late_breakdown").set_index("outcome")
    dq = _read(engine, "vw_dq_summary").sort_values("orders", ascending=False)

    total = monthly["shipments"].sum()
    findings = {
        "shipments": int(_read(engine, "vw_late_breakdown")["shipments"].sum()),
        "on_time_rate": float((monthly["on_time_rate"] * monthly["shipments"]).sum() / total),
        "best_month": monthly.loc[monthly["on_time_rate"].idxmax(), "period"].strftime("%b %Y"),
        "best_month_rate": float(monthly["on_time_rate"].max()),
        "worst_month": monthly.loc[monthly["on_time_rate"].idxmin(), "period"].strftime("%b %Y"),
        "worst_month_rate": float(monthly["on_time_rate"].min()),
        "avg_promised_days": float(breakdown["avg_promised_days"].mean()),
        "late_handling_days": float(breakdown.loc["Late", "avg_handling_days"]),
        "ontime_handling_days": float(breakdown.loc["On time", "avg_handling_days"]),
        "late_last_mile_days": float(breakdown.loc["Late", "avg_last_mile_days"]),
        "ontime_last_mile_days": float(breakdown.loc["On time", "avg_last_mile_days"]),
        "worst_route": worst.iloc[-1]["route_id"],
        "worst_route_rate": float(worst.iloc[-1]["on_time_rate"]),
        "worst_route_shipments": int(worst.iloc[-1]["shipments"]),
        "review_early": float(reviews.iloc[0]["avg_review_score"]),
        "review_8plus_late": float(reviews.iloc[-1]["avg_review_score"]),
        "dq_rules": dq.to_dict(orient="records"),
    }
    (out / "findings.json").write_text(json.dumps(findings, indent=2))
    return findings
