"""Run the full ETL: extract -> transform -> quality checks -> load."""
import uuid
from datetime import datetime
from pathlib import Path

from . import config, extract, load, quality, transform


def run(data_dir: Path, db_url: str) -> dict:
    run_id = str(uuid.uuid4())
    started = datetime.now()
    engine = load.get_engine(db_url)

    raw = extract.extract(data_dir)
    shipments = transform.build_shipments(raw)
    clean, issues = quality.apply_rules(shipments)

    fact = clean[transform.FACT_COLUMNS]
    tables = transform.build_dimensions(fact, raw)
    tables["fact_shipment"] = fact
    tables["dq_issues"] = issues.assign(run_id=run_id)[["run_id", "order_id", "rule_name", "dq_action"]]

    load.load(engine, tables)

    summary = {
        "run_id": run_id,
        "started_at": started,
        "finished_at": datetime.now(),
        "orders_in": len(raw["orders"]),
        "delivered_in": len(shipments),
        "rows_loaded": len(fact),
        "rows_rejected": issues.loc[issues["dq_action"] == quality.REJECT, "order_id"].nunique(),
        "rows_fixed": issues.loc[issues["dq_action"] != quality.REJECT, "order_id"].nunique(),
        "status": "success",
    }
    load.log_run(engine, summary)
    summary["issues"] = quality.summarize(issues)
    return summary
