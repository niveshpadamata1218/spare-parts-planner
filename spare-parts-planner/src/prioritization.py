import numpy as np
import pandas as pd

WEIGHTS = {
    "stockout": 30,
    "demand_trend": 20,
    "historical_stockout": 15,
    "lead_time": 15,
    "inventory": 15,
    "part_class": 5,
}


def _normalize(s):
    s = pd.Series(s, dtype=float)
    lo, hi = s.min(), s.max()
    return pd.Series(np.zeros(len(s)), index=s.index) if hi == lo else (s - lo) / (hi - lo)


def build_priority(featured, demand_model, stockout_model):
    latest = featured.sort_values("period_start_date").groupby(["part_id", "location_id"]).tail(1).copy()
    forecast_features = [
        "demand_lag_1", "demand_lag_3", "demand_lag_6", "rolling_demand_mean",
        "rolling_demand_std", "lagged_closing_inventory", "rolling_inventory_mean",
        "rolling_inventory_std", "inventory_turnover_proxy", "estimated_demand_during_lead_time",
        "month", "month_sin", "month_cos", "lead_time_days", "flight_cycles",
        "part_class", "location_id",
    ]
    latest["forecast_demand"] = np.maximum(demand_model.predict(latest[forecast_features]), 0)
    proba = stockout_model.predict_proba(latest[forecast_features])
    classes = list(stockout_model.named_steps["model"].classes_)
    positive_index = classes.index(1) if 1 in classes else 0
    latest["stockout_probability"] = proba[:, positive_index]
    historic = featured.groupby(["part_id", "location_id"])["stockout_indicator"].mean()
    latest["historical_stockout"] = latest.set_index(["part_id", "location_id"]).index.map(historic)

    latest["available_inventory"] = latest["lagged_closing_inventory"].fillna(latest["closing_inventory"])
    monthly_forecast = latest["forecast_demand"].fillna(latest["demand_quantity"])
    demand_trend = (monthly_forecast - latest["demand_lag_1"].fillna(monthly_forecast)) / (
        latest["demand_lag_1"].clip(lower=1).fillna(1)
    )
    class_weight = latest["part_class"].map({"fast-moving": 1.0, "slow-moving": 0.65, "intermittent": 0.45})
    criticality = latest["ata_chapter"].map(lambda x: 1.0 if x in (32, 49) else (0.8 if x <= 30 else 0.6))

    components = pd.DataFrame(index=latest.index)
    components["stockout"] = _normalize(latest["stockout_probability"]) * WEIGHTS["stockout"]
    components["demand_trend"] = _normalize(demand_trend) * WEIGHTS["demand_trend"]
    components["historical_stockout"] = _normalize(latest["historical_stockout"]) * WEIGHTS["historical_stockout"]
    components["lead_time"] = _normalize(latest["lead_time_days"]) * WEIGHTS["lead_time"]
    components["inventory"] = (1 - _normalize(latest["available_inventory"])) * WEIGHTS["inventory"]
    components["part_class"] = _normalize(class_weight) * WEIGHTS["part_class"]
    latest["priority_score"] = components.sum(axis=1).clip(0, 100).round(1)
    latest["priority_category"] = pd.cut(
        latest["priority_score"], [-1, 39.999, 59.999, 79.999, 100],
        labels=["Low", "Medium", "High", "Critical"],
    )
    latest["demand_trend"] = demand_trend
    latest["inventory_component"] = components["inventory"]
    latest["risk_level"] = pd.cut(
        latest["stockout_probability"], [-0.001, 0.25, 0.50, 0.75, 1.001],
        labels=["Low", "Medium", "High", "Critical"],
    )
    return latest.sort_values("priority_score", ascending=False)
