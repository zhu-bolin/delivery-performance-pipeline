"""Read the raw Olist CSV files into pandas DataFrames."""
from pathlib import Path

import pandas as pd

FILES = {
    "orders": "olist_orders_dataset.csv",
    "items": "olist_order_items_dataset.csv",
    "products": "olist_products_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "customers": "olist_customers_dataset.csv",
    "reviews": "olist_order_reviews_dataset.csv",
    "geo": "olist_geolocation_dataset.csv",
}

ORDER_DATE_COLS = [
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
]


def extract(data_dir: Path) -> dict[str, pd.DataFrame]:
    data_dir = Path(data_dir)
    missing = [f for f in FILES.values() if not (data_dir / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing files in {data_dir}: {missing}. See README for the download step."
        )

    raw = {name: pd.read_csv(data_dir / fname) for name, fname in FILES.items()}
    for col in ORDER_DATE_COLS:
        raw["orders"][col] = pd.to_datetime(raw["orders"][col], errors="coerce")
    return raw
