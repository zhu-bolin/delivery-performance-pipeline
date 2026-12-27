"""Command line entry point.

    python -m dpp run      # ETL into the database
    python -m dpp model    # train + evaluate the late-delivery model
    python -m dpp report   # charts + findings from the SQL views
    python -m dpp all      # all three in order
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from . import config, load, model, pipeline, report


def main() -> None:
    parser = argparse.ArgumentParser(prog="dpp")
    parser.add_argument("command", choices=["run", "model", "report", "all"])
    parser.add_argument("--data-dir", type=Path, default=config.DEFAULT_DATA_DIR)
    parser.add_argument("--db-url", default=config.db_url())
    args = parser.parse_args()

    engine = load.get_engine(args.db_url)

    if args.command in ("run", "all"):
        summary = pipeline.run(args.data_dir, args.db_url)
        print(f"Loaded {summary['rows_loaded']:,} shipments from {summary['delivered_in']:,} delivered orders "
              f"({summary['rows_rejected']:,} rejected, {summary['rows_fixed']:,} kept with a field nulled)")
        print(summary["issues"].to_string(index=False))

    if args.command in ("model", "all"):
        fact = pd.read_sql("SELECT * FROM fact_shipment", engine,
                           parse_dates=["order_purchase_timestamp", "order_delivered_customer_date",
                                        "order_estimated_delivery_date"])
        results = model.train_and_evaluate(fact)
        for f in results["folds"]:
            best = f["models"][results["best_model"]]
            print(f"  test {f['test_period'][0]} to {f['test_period'][1]}: late rate {f['test_late_rate']:.1%}, "
                  f"AUC-PR {best['auc_pr']:.3f} ({best['auc_pr_lift']}x random), "
                  f"AUC-ROC {best['auc_roc']:.3f}, top 10% catches {best['top_decile_capture']:.0%} of late orders")
        print(f"Best model: {results['best_model']} (full results in reports/{model.METRICS_FILE})")

    if args.command in ("report", "all"):
        findings = report.make_report(engine)
        print(f"Report written to {config.REPORTS_DIR}/ "
              f"(on-time rate {findings['on_time_rate']:.1%})")


if __name__ == "__main__":
    main()
