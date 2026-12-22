import sqlite3
import uuid
from datetime import datetime
from pathlib import Path


class PlannerDatabase:
    def __init__(self, db_path):
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    def connect(self):
        return sqlite3.connect(self.db_path)

    def initialize(self):
        with self.connect() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS purchase_orders (
                    po_id TEXT PRIMARY KEY,
                    part_id TEXT NOT NULL,
                    location_id TEXT NOT NULL,
                    vendor_id TEXT NOT NULL,
                    vendor_name TEXT NOT NULL,
                    quantity INTEGER NOT NULL,
                    order_date TEXT NOT NULL,
                    expected_arrival TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS maintenance_actions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    asset_id TEXT NOT NULL,
                    part_id TEXT NOT NULL,
                    location_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE(asset_id, part_id, location_id)
                );
                CREATE TABLE IF NOT EXISTS audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    action TEXT NOT NULL,
                    details TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
            """)

    def approve_reorder(self, part_id, location_id, vendor_id, vendor_name, quantity,
                        order_date, expected_arrival):
        with self.connect() as conn:
            existing = conn.execute(
                "SELECT po_id, status, expected_arrival FROM purchase_orders "
                "WHERE part_id=? AND location_id=? AND status!='RECEIVED'",
                (part_id, location_id),
            ).fetchone()
            if existing:
                return {"po_id": existing[0], "status": existing[1],
                        "expected_arrival": existing[2], "duplicate": True}
            po_id = "PO-" + uuid.uuid4().hex[:8].upper()
            now = datetime.now().isoformat(timespec="seconds")
            conn.execute(
                "INSERT INTO purchase_orders "
                "(po_id, part_id, location_id, vendor_id, vendor_name, quantity, order_date, "
                "expected_arrival, status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'ON ORDER', ?)",
                (po_id, part_id, location_id, vendor_id, vendor_name, int(quantity),
                 order_date, expected_arrival, now),
            )
            conn.execute(
                "INSERT INTO audit_log(action, details, created_at) VALUES (?, ?, ?)",
                ("APPROVE_MOCK_REORDER",
                 f"{po_id} | {part_id} | {location_id} | {vendor_name} | qty {quantity}",
                 now),
            )
        return {"po_id": po_id, "status": "ON ORDER", "expected_arrival": expected_arrival,
                "duplicate": False}

    def get_orders(self):
        import pandas as pd
        with self.connect() as conn:
            return pd.read_sql_query("SELECT * FROM purchase_orders ORDER BY created_at DESC", conn)

    def update_order_status(self, po_id, status):
        now = datetime.now().isoformat(timespec="seconds")
        with self.connect() as conn:
            conn.execute("UPDATE purchase_orders SET status=? WHERE po_id=?", (status, po_id))
            conn.execute("INSERT INTO audit_log(action, details, created_at) VALUES (?, ?, ?)",
                         ("ORDER_STATUS_UPDATE", f"{po_id} -> {status}", now))

    def set_maintenance_status(self, asset_id, part_id, location_id, status):
        now = datetime.now().isoformat(timespec="seconds")
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO maintenance_actions(asset_id, part_id, location_id, status, updated_at) "
                "VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(asset_id, part_id, location_id) "
                "DO UPDATE SET status=excluded.status, updated_at=excluded.updated_at",
                (asset_id, part_id, location_id, status, now),
            )
            conn.execute("INSERT INTO audit_log(action, details, created_at) VALUES (?, ?, ?)",
                         ("MAINTENANCE_STATUS_UPDATE",
                          f"{asset_id} | {part_id} | {location_id} -> {status}", now))

    def get_maintenance_statuses(self):
        import pandas as pd
        with self.connect() as conn:
            return pd.read_sql_query("SELECT * FROM maintenance_actions", conn)

    def get_audit_log(self):
        import pandas as pd
        with self.connect() as conn:
            return pd.read_sql_query("SELECT * FROM audit_log ORDER BY id DESC", conn)

    def reset_demo(self):
        with self.connect() as conn:
            conn.execute("DELETE FROM purchase_orders")
            conn.execute("DELETE FROM maintenance_actions")
            conn.execute("DELETE FROM audit_log")
