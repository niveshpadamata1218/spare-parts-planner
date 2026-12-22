from pathlib import Path
import pandas as pd
from src.preprocessing import load_spare_parts, engineer_features
from src.models import train_demand_model, train_stockout_model
from src.prioritization import build_priority
from src.vendor_logic import rank_vendors
from src.recommendations import calculate_recommendations

ROOT = Path(__file__).resolve().parents[1]


def test_priority_vendor_and_reorder_outputs():
    featured = engineer_features(load_spare_parts(ROOT / "data" / "spare_parts.csv"))
    demand, _, _ = train_demand_model(featured)
    stockout, _, _ = train_stockout_model(featured)
    priority = build_priority(featured, demand, stockout)
    assert priority["priority_score"].between(0, 100).all()
    vendors = pd.read_csv(ROOT / "data" / "vendors.csv")
    ranked = rank_vendors(vendors, "Western", "fast-moving")
    assert ranked.iloc[0]["regional_match"] == 1
    recs = calculate_recommendations(priority, vendors)
    assert recs["reorder_quantity"].ge(0).all()
    assert recs["recommended_order_date"].notna().all()
