def priority_explanation(row):
    risk = row["risk_level"]
    stock = int(row["available_inventory"])
    forecast = float(row["forecast_demand"])
    lead = int(row["lead_time_days"])
    return (
        f"{row['part_id']} at {row['location_id']} is {row['priority_category']} priority "
        f"because the stockout risk is {risk} ({row['stockout_probability']:.1%}), "
        f"forecast demand is {forecast:.1f} units, available stock is {stock}, and "
        f"supplier lead time is {lead} days. This combines model predictions with the "
        "documented business priority weights. Consider replenishment or maintenance review."
    )


def reorder_explanation(row):
    days = max(0, (row["shortage_date"] - row["recommended_order_date"]).days)
    return (
        f"Recommended for replenishment because forecast demand is {row['forecast_demand']:.1f} "
        f"units and inventory is {int(row['available_inventory'])}. The system targets delivery "
        f"before the modeled shortage around {row['shortage_date'].strftime('%Y-%m-%d')}. "
        f"{row['recommended_vendor']} is ranked highest for this region and part class "
        f"(vendor score {row['vendor_score']:.1f})."
    )
