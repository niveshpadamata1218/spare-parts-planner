import numpy as np
import pandas as pd
from pathlib import Path

SEED = 42
rng = np.random.default_rng(SEED)
rows = []
locations = {"Loc-1": "Western", "Loc-2": "Eastern", "Loc-3": "Central"}
aircraft_types = ["A320", "B737", "A350"]

for part_no in range(1, 61):
    part_id = f"P-{100 + part_no - 1}"
    part_class = ["fast-moving", "slow-moving", "intermittent"][(part_no - 1) % 3]
    ata = 20 + ((part_no - 1) % 60)
    aircraft = aircraft_types[(part_no - 1) % 3]
    base = {"fast-moving": 28, "slow-moving": 12, "intermittent": 5}[part_class]
    lead = 4 + (part_no % 15)
    if part_id == "P-101":
        base, lead = 22, 18
    for location_idx, location_id in enumerate(locations, start=1):
        opening = 260 if part_class == "fast-moving" else 180
        if part_id == "P-101" and location_id == "Loc-1":
            opening = 42
        for month_idx in range(72):
            date = pd.Timestamp("2018-01-01") + pd.DateOffset(months=month_idx)
            seasonal = 1 + 0.18 * np.sin(2 * np.pi * month_idx / 12)
            trend = 1 + month_idx * (0.004 if part_class == "fast-moving" else 0.0015)
            noise = rng.normal(1, 0.12)
            demand = max(0, round(base * seasonal * trend * noise * (1 + 0.05 * location_idx)))
            if part_id == "P-101" and location_id == "Loc-1" and month_idx >= 66:
                demand = int(demand * (1.18 + (month_idx - 66) * 0.08))
            issues = demand if month_idx % 8 != 1 else max(0, demand - rng.integers(0, 3))
            receipts = max(0, round(demand + rng.normal(opening * 0.06, 3)))
            if part_id == "P-101" and location_id == "Loc-1":
                receipts = max(0, round(demand * 0.55 + rng.normal(2, 1)))
            closing = max(0, opening + receipts - issues)
            stockout = int(closing <= max(3, demand * 0.35))
            if month_idx >= 48 and (part_no * 10 + location_idx * 7 + month_idx) % 17 == 0:
                closing = max(0, round(closing * 0.20))
                stockout = 1
            if part_id == "P-101" and location_id == "Loc-1" and month_idx >= 64:
                stockout = int(month_idx % 3 != 0)
            flight_cycles = int(rng.integers(420, 900) * (1 + location_idx * 0.03))
            lead_time = lead + (rng.integers(0, 5) if part_id == "P-101" else rng.integers(-1, 3))
            rows.append({
                "part_id": part_id,
                "part_class": part_class,
                "ata_chapter": ata,
                "aircraft_type": aircraft,
                "location_id": location_id,
                "period_start_date": date.strftime("%Y-%m-%d"),
                "demand_quantity": demand,
                "issues_quantity": issues,
                "opening_inventory": opening,
                "closing_inventory": closing,
                "stockout_indicator": stockout,
                "flight_cycles": flight_cycles,
                "lead_time_days": max(1, lead_time),
            })
            opening = closing

data_path = Path(__file__).with_name("spare_parts.csv")
pd.DataFrame(rows).to_csv(data_path, index=False)

vendors = [
    ["V-001", "Western Industrial Supplies", "Western", "fast-moving", 8, 96, 95, 0.92, 2],
    ["V-002", "Western Aero Components", "Western", "slow-moving", 12, 93, 91, 0.88, 4],
    ["V-003", "Western Precision Parts", "Western", "intermittent", 10, 95, 94, 1.02, 3],
    ["V-004", "Eastern Aviation Supply", "Eastern", "fast-moving", 14, 92, 90, 0.86, 5],
    ["V-005", "Eastern Maintenance Group", "Eastern", "slow-moving", 11, 94, 93, 0.95, 3],
    ["V-006", "Eastern Parts Network", "Eastern", "intermittent", 16, 89, 87, 0.83, 7],
    ["V-007", "Central Aircraft Solutions", "Central", "fast-moving", 9, 97, 96, 0.94, 1],
    ["V-008", "Central Fleet Supply", "Central", "slow-moving", 13, 91, 89, 0.90, 6],
    ["V-009", "Central Repair Logistics", "Central", "intermittent", 15, 90, 88, 0.84, 5],
]
vendor_columns = ["vendor_id", "vendor_name", "region_served", "part_class_specialty", "avg_lead_time_days", "reliability_pct", "on_time_pct", "cost_index", "historical_delay_count"]
pd.DataFrame(vendors, columns=vendor_columns).to_csv(Path(__file__).with_name("vendors.csv"), index=False)
print(f"Generated {len(rows)} records")
