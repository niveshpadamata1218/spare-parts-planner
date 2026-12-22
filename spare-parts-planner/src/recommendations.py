import pandas as pd
import numpy as np

REFERENCE_DATE = pd.Timestamp("2026-12-14")


def location_name(location_id):
    return {"Loc-1": "Western", "Loc-2": "Eastern", "Loc-3": "Central"}.get(location_id, location_id)


def calculate_recommendations(priority_df, vendors):
    recommendations = []
    for _, row in priority_df.iterrows():
        region = location_name(row["location_id"])
        forecast = float(row["forecast_demand"])
        lead_days = int(row["lead_time_days"])
        available = float(row["available_inventory"])
        daily_consumption = forecast / 30
        demand_lead = daily_consumption * lead_days
        safety_stock = forecast * 0.20
        reorder_quantity = max(0, int(np.ceil(demand_lead + safety_stock - available)))
        if row["stockout_probability"] >= 0.50 or reorder_quantity > 0:
            status = "REORDER REQUIRED"
        else:
            status = "MONITOR"
        ranked = rank_dummy(vendors, region, row["part_class"])
        vendor = ranked.iloc[0]
        daily_forecast = forecast / 30
        shortage_days = int(max(1, available / max(daily_forecast, 0.1)))
        shortage_date = REFERENCE_DATE + pd.Timedelta(days=shortage_days)
        order_date = shortage_date - pd.Timedelta(days=int(vendor["avg_lead_time_days"]))
        recommendations.append({
            **row.to_dict(),
            "forecast_demand": forecast,
            "available_inventory": available,
            "reorder_quantity": reorder_quantity,
            "status": status,
            "recommended_vendor": vendor["vendor_name"],
            "vendor_id": vendor["vendor_id"],
            "vendor_lead_time": int(vendor["avg_lead_time_days"]),
            "vendor_reliability": float(vendor["reliability_pct"]),
            "vendor_on_time": float(vendor["on_time_pct"]),
            "vendor_cost": float(vendor["cost_index"]),
            "regional_fit": vendor["regional_fit"],
            "vendor_score": float(vendor["vendor_score"]),
            "shortage_date": shortage_date,
            "recommended_order_date": order_date,
        })
    return pd.DataFrame(recommendations)


def rank_dummy(vendors, region, part_class):
    from src.vendor_logic import rank_vendors
    return rank_vendors(vendors, region, part_class)
