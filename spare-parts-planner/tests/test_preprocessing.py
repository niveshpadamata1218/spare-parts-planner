from pathlib import Path
import pandas as pd
from src.preprocessing import load_spare_parts, engineer_features

ROOT = Path(__file__).resolve().parents[1]


def test_dataset_shape_and_columns():
    df = load_spare_parts(ROOT / "data" / "spare_parts.csv")
    assert df.shape[0] == 12960
    assert df["part_id"].nunique() == 60
    assert df["location_id"].nunique() == 3


def test_features_do_not_use_current_closing_inventory():
    raw = load_spare_parts(ROOT / "data" / "spare_parts.csv")
    featured = engineer_features(raw)
    assert "lagged_closing_inventory" in featured
    assert (featured["lagged_closing_inventory"] != featured["closing_inventory"]).any()
    assert featured["demand_next_month"].notna().all()
