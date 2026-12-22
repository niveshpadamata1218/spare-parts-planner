import pandas as pd
import numpy as np


def rank_vendors(vendors, region, part_class):
    data = vendors.copy()
    data["lead_component"] = 1 - (data["avg_lead_time_days"] - data["avg_lead_time_days"].min()) / (
        data["avg_lead_time_days"].max() - data["avg_lead_time_days"].min() + 1e-9
    )
    data["cost_component"] = 1 - (data["cost_index"] - data["cost_index"].min()) / (
        data["cost_index"].max() - data["cost_index"].min() + 1e-9
    )
    data["regional_match"] = (data["region_served"].str.lower() == region.lower()).astype(float)
    data["specialty_match"] = (data["part_class_specialty"].str.lower() == part_class.lower()).astype(float)
    data["vendor_score"] = (
        0.40 * data["reliability_pct"] / 100
        + 0.30 * data["lead_component"]
        + 0.20 * data["regional_match"]
        + 0.10 * data["cost_component"]
    ) * 100
    data["vendor_score"] += data["specialty_match"] * 3
    data["regional_fit"] = data["regional_match"].map({1.0: "Regional Specialist", 0.0: "Alternate Region"})
    return data.sort_values(["vendor_score"], ascending=False).reset_index(drop=True)
