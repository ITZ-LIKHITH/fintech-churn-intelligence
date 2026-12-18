"""Add retention lifecycle fields and active-action uniqueness; safe to rerun."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sqlalchemy import inspect, text
from database.connection import get_engine


def migrate():
    engine = get_engine()
    try:
        with engine.begin() as connection:
            columns = {item["name"] for item in inspect(connection).get_columns("retention_actions")}
            for name in ["updated_at", "cancelled_at"]:
                if name not in columns:
                    connection.execute(text(f"ALTER TABLE retention_actions ADD COLUMN {name} DATETIME(6) NULL"))
            duplicates = connection.execute(text("SELECT customer_id, action_type FROM retention_actions WHERE status IN ('planned','in_progress') GROUP BY customer_id, action_type HAVING COUNT(*) > 1")).first()
            if duplicates:
                raise ValueError("Duplicate active actions exist; resolve them before adding uniqueness.")
            if "active_customer_id" not in columns:
                connection.execute(text("ALTER TABLE retention_actions ADD COLUMN active_customer_id VARCHAR(32) GENERATED ALWAYS AS (CASE WHEN status IN ('planned','in_progress') THEN customer_id ELSE NULL END) STORED"))
            indexes = {item["name"] for item in inspect(connection).get_indexes("retention_actions")}
            if "uq_active_retention" not in indexes:
                connection.execute(text("ALTER TABLE retention_actions ADD UNIQUE KEY uq_active_retention (active_customer_id, action_type)"))
        print("Retention migration complete.")
    finally:
        engine.dispose()


if __name__ == "__main__":
    migrate()
