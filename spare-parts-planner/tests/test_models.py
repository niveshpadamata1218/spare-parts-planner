from pathlib import Path
from src.preprocessing import load_spare_parts, engineer_features
from src.models import train_demand_model, train_stockout_model

ROOT = Path(__file__).resolve().parents[1]


def test_models_train_and_generate_probabilities():
    featured = engineer_features(load_spare_parts(ROOT / "data" / "spare_parts.csv"))
    demand, _, demand_test = train_demand_model(featured)
    stockout, _, stockout_test = train_stockout_model(featured)
    assert demand is not None
    assert stockout is not None
    assert demand_test["forecast"].ge(0).all()
    assert stockout_test["stockout_probability"].between(0, 1).all()
