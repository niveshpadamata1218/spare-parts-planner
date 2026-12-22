import pandas as pd
import numpy as np

REQUIRED_COLUMNS = [
    "part_id", "part_class", "ata_chapter", "aircraft_type", "location_id",
    "period_start_date", "demand_quantity", "issues_quantity", "opening_inventory",
    "closing_inventory", "stockout_indicator", "flight_cycles", "lead_time_days",
]


def load_spare_parts(path):
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    df = df[REQUIRED_COLUMNS].copy()
    df["period_start_date"] = pd.to_datetime(df["period_start_date"], errors="coerce")
    if df["period_start_date"].isna().any():
        raise ValueError("Invalid dates found in period_start_date")
    numeric = ["demand_quantity", "issues_quantity", "opening_inventory", "closing_inventory",
               "stockout_indicator", "flight_cycles", "lead_time_days"]
    for col in numeric:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df[numeric] = df[numeric].fillna(df[numeric].median())
    df = df.sort_values(["part_id", "location_id", "period_start_date"])
    df["_duplicate"] = df.duplicated(
        ["part_id", "location_id", "period_start_date"], keep=False
    )
    return df


def inventory_validation(df):
    # Receipts are not present in the source schema, so the expected formula can only
    # be used as a movement check against the observed inventory-to-demand relationship.
    actual_change = df["closing_inventory"] - df["opening_inventory"]
    demand_proxy_change = -df["issues_quantity"]
    residual = actual_change - demand_proxy_change
    return pd.DataFrame({
        "period_start_date": df["period_start_date"],
        "part_id": df["part_id"],
        "location_id": df["location_id"],
        "opening_inventory": df["opening_inventory"],
        "closing_inventory": df["closing_inventory"],
        "issues_quantity": df["issues_quantity"],
        "demand_proxy_residual": residual,
    })


def engineer_features(df):
    data = df.copy()
    group = ["part_id", "location_id"]
    data["demand_lag_1"] = data.groupby(group)["demand_quantity"].shift(1)
    data["demand_lag_3"] = data.groupby(group)["demand_quantity"].shift(3)
    data["demand_lag_6"] = data.groupby(group)["demand_quantity"].shift(6)
    data["rolling_demand_mean"] = data.groupby(group)["demand_quantity"].shift(1).groupby(
        [data["part_id"], data["location_id"]]
    ).transform(lambda s: s.rolling(3, min_periods=1).mean())
    data["rolling_demand_std"] = data.groupby(group)["demand_quantity"].shift(1).groupby(
        [data["part_id"], data["location_id"]]
    ).transform(lambda s: s.rolling(3, min_periods=1).std()).fillna(0)
    data["lagged_closing_inventory"] = data.groupby(group)["closing_inventory"].shift(1)
    inventory_shifted = data.groupby(group)["closing_inventory"].shift(1)
    data["rolling_inventory_mean"] = inventory_shifted.groupby(
        [data["part_id"], data["location_id"]]
    ).transform(lambda s: s.rolling(3, min_periods=1).mean())
    data["rolling_inventory_std"] = inventory_shifted.groupby(
        [data["part_id"], data["location_id"]]
    ).transform(lambda s: s.rolling(3, min_periods=1).std()).fillna(0)
    data["inventory_turnover_proxy"] = data["demand_quantity"].shift(1).fillna(0) / (
        data["lagged_closing_inventory"].clip(lower=1)
    )
    data["estimated_demand_during_lead_time"] = data["rolling_demand_mean"].fillna(
        data["demand_quantity"]
    ) * (data["lead_time_days"] / 30)
    data["month"] = data["period_start_date"].dt.month
    data["month_sin"] = np.sin(2 * np.pi * data["month"] / 12)
    data["month_cos"] = np.cos(2 * np.pi * data["month"] / 12)
    data["demand_next_month"] = data.groupby(group)["demand_quantity"].shift(-1)
    data["stockout_next_period"] = data.groupby(group)["stockout_indicator"].shift(-1)
    return data.dropna(subset=["demand_next_month", "stockout_next_period"]).copy()
