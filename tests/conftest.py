"""A tiny hand-built dataset where every right answer is known in advance."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

T = pd.Timestamp


def _orders():
    rows = [
        # order_id, status, purchase, approved, carrier, delivered, estimated
        ("o_ontime", "delivered", T("2018-01-01 10:00"), T("2018-01-01 12:00"),
         T("2018-01-03"), T("2018-01-10 18:00"), T("2018-01-10")),           # arrives ON the promised date
        ("o_late", "delivered", T("2018-01-02 10:00"), T("2018-01-02 11:00"),
         T("2018-01-04"), T("2018-01-15 09:00"), T("2018-01-12")),           # 3 days late
        ("o_bad_dates", "delivered", T("2018-01-05 10:00"), T("2018-01-05 11:00"),
         T("2018-01-06"), T("2018-01-04 09:00"), T("2018-01-20")),           # delivered before purchase
        ("o_early_handoff", "delivered", T("2018-01-06 10:00"), T("2018-01-08 11:00"),
         T("2018-01-07"), T("2018-01-12 09:00"), T("2018-01-20")),           # carrier before approval
        ("o_shipped", "shipped", T("2018-01-07 10:00"), T("2018-01-07 11:00"),
         T("2018-01-08"), pd.NaT, T("2018-01-25")),                          # not delivered yet
    ]
    cols = ["order_id", "order_status", "order_purchase_timestamp", "order_approved_at",
            "order_delivered_carrier_date", "order_delivered_customer_date",
            "order_estimated_delivery_date"]
    df = pd.DataFrame(rows, columns=cols)
    df["customer_id"] = "c_" + df["order_id"]
    return df


@pytest.fixture
def raw():
    orders = _orders()
    customers = pd.DataFrame({
        "customer_id": orders["customer_id"],
        "customer_unique_id": orders["customer_id"],
        "customer_zip_code_prefix": 20000,          # Rio de Janeiro
        "customer_city": "rio de janeiro",
        "customer_state": "RJ",
    })
    items = pd.DataFrame({
        "order_id": orders["order_id"],
        "order_item_id": 1,
        "product_id": "p1",
        "seller_id": "s1",
        "shipping_limit_date": "2018-01-01",
        "price": 100.0,
        "freight_value": 20.0,
    })
    products = pd.DataFrame({"product_id": ["p1"], "product_category_name": ["cama_mesa_banho"],
                             "product_weight_g": [2000]})
    sellers = pd.DataFrame({"seller_id": ["s1"], "seller_zip_code_prefix": [1000],   # Sao Paulo
                            "seller_city": ["sao paulo"], "seller_state": ["SP"]})
    reviews = pd.DataFrame({"review_id": ["r1", "r2"], "order_id": ["o_ontime", "o_late"],
                            "review_score": [5, 1]})
    geo = pd.DataFrame({
        "geolocation_zip_code_prefix": [1000, 20000, 20000],
        "geolocation_lat": [-23.55, -22.91, 40.0],      # third point is outside Brazil
        "geolocation_lng": [-46.63, -43.17, -3.0],
    })
    return {"orders": orders, "customers": customers, "items": items, "products": products,
            "sellers": sellers, "reviews": reviews, "geo": geo}
