"""Turn raw Olist tables into a star schema.

Grain of the fact table: one row per delivered order (a "shipment").
Olist gives one promised date and one delivered date per order, so the order is
the natural unit for on-time measurement.

Timeline of a shipment:
    purchase -> approved -> handed to carrier -> delivered to customer
                 |___ handling (seller) ___|  |_____ last mile (carrier) ____|
"""
import numpy as np
import pandas as pd

from . import config


def haversine_km(lat1, lng1, lat2, lng2):
    """Great-circle distance in km. Works on scalars or numpy/pandas arrays."""
    r = 6371.0
    lat1, lng1, lat2, lng2 = map(np.radians, (lat1, lng1, lat2, lng2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lng2 - lng1) / 2) ** 2)
    return 2 * r * np.arcsin(np.sqrt(a))


def zip_centroids(geo: pd.DataFrame) -> pd.DataFrame:
    """Average lat/lng per 5-digit zip prefix, ignoring points outside Brazil."""
    lat_ok = geo["geolocation_lat"].between(*config.BRAZIL_LAT)
    lng_ok = geo["geolocation_lng"].between(*config.BRAZIL_LNG)
    return (geo[lat_ok & lng_ok]
            .groupby("geolocation_zip_code_prefix")[["geolocation_lat", "geolocation_lng"]]
            .mean()
            .rename(columns={"geolocation_lat": "lat", "geolocation_lng": "lng"}))


def order_items_summary(items: pd.DataFrame, products: pd.DataFrame) -> pd.DataFrame:
    """Collapse item rows to one row per order."""
    items = items.merge(products[["product_id", "product_weight_g", "product_category_name"]],
                        on="product_id", how="left")
    items = items.sort_values(["order_id", "order_item_id"])
    return items.groupby("order_id").agg(
        n_items=("order_item_id", "count"),
        n_sellers=("seller_id", "nunique"),
        seller_id=("seller_id", "first"),            # seller of the first item
        product_category=("product_category_name", "first"),
        price_total=("price", "sum"),
        freight_total=("freight_value", "sum"),
        weight_kg=("product_weight_g", lambda w: w.sum(min_count=1) / 1000),
    ).reset_index()


def days_between(later: pd.Series, earlier: pd.Series) -> pd.Series:
    return (later - earlier).dt.total_seconds() / 86400


def build_shipments(raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One wide row per delivered order with all timing, cost, and route fields."""
    orders = raw["orders"]
    orders = orders[orders["order_status"] == "delivered"].copy()

    df = (orders
          .merge(raw["customers"][["customer_id", "customer_zip_code_prefix", "customer_state"]],
                 on="customer_id", how="left")
          .merge(order_items_summary(raw["items"], raw["products"]), on="order_id", how="left")
          .merge(raw["sellers"][["seller_id", "seller_zip_code_prefix", "seller_state"]],
                 on="seller_id", how="left"))

    # Distance between seller and customer zip-prefix centroids
    cent = zip_centroids(raw["geo"])
    s = cent.reindex(df["seller_zip_code_prefix"]).to_numpy()
    c = cent.reindex(df["customer_zip_code_prefix"]).to_numpy()
    df["distance_km"] = haversine_km(s[:, 0], s[:, 1], c[:, 0], c[:, 1])

    purchase = df["order_purchase_timestamp"]
    delivered = df["order_delivered_customer_date"]
    estimated = df["order_estimated_delivery_date"]

    df["promised_days"] = days_between(estimated, purchase)
    df["transit_days"] = days_between(delivered, purchase)
    df["handling_days"] = days_between(df["order_delivered_carrier_date"], df["order_approved_at"])
    df["last_mile_days"] = days_between(delivered, df["order_delivered_carrier_date"])

    # The promise is a calendar date, so arriving any time on that date counts as on time.
    df["days_late"] = (delivered.dt.normalize() - estimated.dt.normalize()).dt.days
    df["is_late"] = df["days_late"] > 0

    reviews = raw["reviews"].groupby("order_id")["review_score"].mean()
    df["review_score"] = df["order_id"].map(reviews)

    df["route_id"] = df["seller_state"] + "->" + df["customer_state"]
    df["purchase_date_key"] = purchase.dt.strftime("%Y%m%d").astype("Int64")
    return df


FACT_COLUMNS = [
    "order_id", "purchase_date_key", "route_id", "seller_id", "customer_state",
    "order_purchase_timestamp", "order_approved_at", "order_delivered_carrier_date",
    "order_delivered_customer_date", "order_estimated_delivery_date",
    "n_items", "n_sellers", "product_category", "price_total", "freight_total", "weight_kg",
    "distance_km", "promised_days", "transit_days", "handling_days", "last_mile_days",
    "days_late", "is_late", "review_score",
]


def build_dimensions(fact: pd.DataFrame, raw: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    routes = (fact[["route_id"]].drop_duplicates()
              .assign(origin_state=lambda d: d["route_id"].str.split("->").str[0],
                      dest_state=lambda d: d["route_id"].str.split("->").str[1]))
    routes["is_intrastate"] = routes["origin_state"] == routes["dest_state"]

    sellers = (raw["sellers"][raw["sellers"]["seller_id"].isin(fact["seller_id"])]
               .rename(columns={"seller_zip_code_prefix": "zip_prefix",
                                "seller_city": "city", "seller_state": "state"}))

    days = pd.date_range(fact["order_purchase_timestamp"].min().normalize(),
                         fact["order_purchase_timestamp"].max().normalize(), freq="D")
    dates = pd.DataFrame({
        "date_key": days.strftime("%Y%m%d").astype(int),
        "date": days.date,
        "year": days.year,
        "quarter": days.quarter,
        "month": days.month,
        "month_name": days.strftime("%b"),
        "weekday": days.strftime("%a"),
        "is_weekend": days.day_of_week >= 5,
    })
    return {"dim_route": routes.reset_index(drop=True),
            "dim_seller": sellers.reset_index(drop=True),
            "dim_date": dates}
