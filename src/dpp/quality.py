"""Data-quality rules.

Each rule finds rows that FAIL it and says what to do with them:

- "reject": the row can't be trusted for on-time measurement, so it is kept
  out of the fact table.
- "null:<columns>": the row is fine for on-time measurement, but one derived
  field is not (e.g. a carrier handoff logged before the order was approved
  makes handling time negative). Those fields are set to NULL instead of
  throwing the whole shipment away.

Every failure is written to dq_issues with its rule and action, so nothing
disappears silently and every change can be audited.
"""
import pandas as pd

from . import config

REJECT = "reject"

RULES = {
    # Breaks on-time measurement -> reject
    "missing_delivered_date": (
        lambda d: d["order_delivered_customer_date"].isna(), REJECT),
    "missing_items": (
        lambda d: d["n_items"].isna(), REJECT),
    "delivered_before_purchase": (
        lambda d: d["order_delivered_customer_date"] < d["order_purchase_timestamp"], REJECT),
    "negative_freight": (
        lambda d: d["freight_total"] < 0, REJECT),
    "transit_too_long": (
        lambda d: d["transit_days"] > config.MAX_REASONABLE_TRANSIT_DAYS, REJECT),

    # Only one stage of the timeline is unreliable -> null that stage
    "missing_approved_date": (
        lambda d: d["order_approved_at"].isna(), "null:handling_days"),
    "missing_carrier_date": (
        lambda d: d["order_delivered_carrier_date"].isna(), "null:handling_days,last_mile_days"),
    "carrier_before_approval": (
        lambda d: d["order_delivered_carrier_date"] < d["order_approved_at"], "null:handling_days"),
    "delivered_before_carrier": (
        lambda d: d["order_delivered_customer_date"] < d["order_delivered_carrier_date"],
        "null:last_mile_days"),
    "missing_location": (
        lambda d: d["distance_km"].isna(), "null:distance_km"),
}


def apply_rules(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (cleaned rows, issues log). A row that breaks several rules is logged once per rule."""
    if df["order_id"].duplicated().any():
        raise ValueError("order_id is not unique: the fact table grain is broken upstream")

    df = df.copy()
    reject = pd.Series(False, index=df.index)
    issues = []
    # Evaluate every rule on the original values before changing anything
    masks = {name: rule(df).fillna(False).astype(bool) for name, (rule, _) in RULES.items()}

    for name, (_, action) in RULES.items():
        mask = masks[name]
        if not mask.any():
            continue
        issues.append(pd.DataFrame({"order_id": df.loc[mask, "order_id"],
                                    "rule_name": name, "dq_action": action}))
        if action == REJECT:
            reject |= mask
        else:
            cols = action.split(":", 1)[1].split(",")
            df.loc[mask, cols] = None

    issues_df = (pd.concat(issues, ignore_index=True) if issues
                 else pd.DataFrame(columns=["order_id", "rule_name", "dq_action"]))
    return df[~reject].copy(), issues_df


def summarize(issues: pd.DataFrame) -> pd.DataFrame:
    return issues.groupby(["rule_name", "dq_action"]).size().rename("orders").reset_index()
