from pathlib import Path
from src.database import PlannerDatabase


def test_purchase_order_persistence_and_duplicate_prevention(tmp_path):
    db = PlannerDatabase(tmp_path / "test.db")
    first = db.approve_reorder("P-101", "Loc-1", "V-001", "Test Vendor", 10,
                               "2026-12-14", "2026-12-22")
    second = db.approve_reorder("P-101", "Loc-1", "V-002", "Other Vendor", 20,
                                "2026-12-15", "2026-12-25")
    assert not first["duplicate"]
    assert second["duplicate"]
    assert len(db.get_orders()) == 1
    db.update_order_status(first["po_id"], "RECEIVED")
    assert db.get_orders().iloc[0]["status"] == "RECEIVED"
