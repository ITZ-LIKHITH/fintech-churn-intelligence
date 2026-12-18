"""Validate and import original CSV exports without running model inference."""
import hashlib
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sqlalchemy import MetaData, Table, select, func, text
from sqlalchemy.dialects.mysql import insert

from database.connection import ROOT

CUSTOMER_COLUMNS = [
    "customer_id", "age", "region", "employment_type", "annual_income_inr",
    "account_tenure_months", "app_plan", "risk_segment", "monthly_transactions",
    "monthly_spend_inr", "average_balance_inr", "failed_payments_6m",
    "support_tickets_6m", "days_since_last_login", "has_savings_goal",
    "auto_save_enabled", "churn_90d",
]


def validate_frames(customers, historical, config):
    if list(customers.columns) != CUSTOMER_COLUMNS:
        raise ValueError("Customer CSV columns/order differ from the inspected schema.")
    required = {"customer_id", "actual_churn", "predicted_churn", "churn_probability",
                "risk_category", "recommended_action"}
    if not required.issubset(historical.columns):
        raise ValueError("Historical report is missing required columns.")
    for name, frame in [("customers", customers), ("historical predictions", historical)]:
        if frame.empty or frame.isna().any().any():
            raise ValueError(f"Empty records or missing values in {name}.")
        ids = frame.customer_id
        if ids.duplicated().any() or not ids.str.fullmatch(r"[A-Za-z0-9_-]{1,32}").all():
            raise ValueError(f"Invalid or duplicate customer IDs in {name}.")
    missing = set(historical.customer_id) - set(customers.customer_id)
    if missing:
        raise ValueError(f"Historical customer IDs missing from dataset: {sorted(missing)[:5]}")
    strings = {"customer_id": 32, "region": 32, "employment_type": 64, "app_plan": 32, "risk_segment": 32}
    for column, limit in strings.items():
        if customers[column].str.len().gt(limit).any():
            raise ValueError(f"Customer column exceeds SQL length: {column}")
    for column in set(CUSTOMER_COLUMNS) - set(strings):
        values = pd.to_numeric(customers[column], errors="raise").to_numpy()
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"Invalid numeric customer column: {column}")
        if column not in {"annual_income_inr", "monthly_spend_inr", "average_balance_inr"}:
            limit = 2147483647 if column in {"monthly_transactions", "days_since_last_login"} else 32767
            if (values != np.floor(values)).any() or (values > limit).any():
                raise ValueError(f"Customer integer outside SQL range: {column}")
    for frame, columns in [(customers, ["churn_90d", "has_savings_goal", "auto_save_enabled"]),
                            (historical, ["actual_churn", "predicted_churn"])]:
        for column in columns:
            if not frame[column].isin([0, 1]).all():
                raise ValueError(f"Nonbinary values in {column}")
    p = historical.churn_probability.to_numpy(dtype=float)
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid historical probabilities.")
    for key in ["classification_threshold", "medium_risk_threshold", "high_risk_threshold"]:
        if not isinstance(config.get(key), (int, float)) or not 0 <= config[key] <= 1:
            raise ValueError(f"Invalid configured threshold: {key}")
    if config["medium_risk_threshold"] >= config["high_risk_threshold"]:
        raise ValueError("Invalid risk threshold order.")
    if not np.array_equal(historical.predicted_churn, (p >= config["classification_threshold"]).astype(int)):
        raise ValueError("Saved historical classifications disagree with configured threshold.")
    risk = np.select([p >= config["high_risk_threshold"], p >= config["medium_risk_threshold"]],
                     ["High Risk", "Medium Risk"], default="Low Risk")
    if not np.array_equal(historical.risk_category, risk):
        raise ValueError("Saved risk categories disagree with configured thresholds.")
    actual = customers.set_index("customer_id").loc[historical.customer_id, "churn_90d"].to_numpy()
    if not np.array_equal(actual, historical.actual_churn):
        raise ValueError("Historical labels disagree with customer labels.")
    if historical.recommended_action.str.len().gt(255).any():
        raise ValueError("Recommendation exceeds SQL length.")


def insert_chunks(connection, table, records, chunk_size):
    """Update imported values on matching natural keys; preserve original import time."""
    for start in range(0, len(records), chunk_size):
        statement = insert(table)
        excluded = {"prediction_id", "imported_at"}
        updates = {column.name: statement.inserted[column.name]
                   for column in table.columns if column.name not in excluded}
        connection.execute(statement.on_duplicate_key_update(**updates), records[start:start + chunk_size])


def import_data(engine, root=ROOT, chunk_size=1000, expected_counts=(100000, 20000)):
    if not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer.")
    customers = pd.read_csv(root / "data/cleaned_fintech_customers.csv")
    historical = pd.read_csv(root / "outputs/customer_risk_report.csv")
    config = json.loads((root / "models/model_config.json").read_text())
    validate_frames(customers, historical, config)
    if expected_counts is not None and (len(customers), len(historical)) != expected_counts:
        raise ValueError("Source record counts differ from expected customer/test counts.")
    version = "sha256:" + hashlib.sha256((root / "models/best_model.joblib").read_bytes()).hexdigest()
    # This identifies the current saved model; historical CSV itself has no model-version metadata.
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    predictions = historical[["customer_id", "actual_churn", "predicted_churn", "churn_probability",
                              "risk_category", "recommended_action"]].copy()
    predictions["model_version"] = version
    predictions["prediction_source"] = "historical_test"
    predictions["source_record_key"] = "customer_risk_report.csv"
    predictions["prediction_timestamp"] = None
    predictions["imported_at"] = now
    for key in ["classification_threshold", "medium_risk_threshold", "high_risk_threshold"]:
        predictions[key] = config[key]
    # One transaction covers both datasets and post-import validation.
    with engine.begin() as connection:
        metadata = MetaData()
        customer_table = Table("customers", metadata, autoload_with=connection)
        prediction_table = Table("predictions", metadata, autoload_with=connection)
        # Reflected MySQL DOUBLE defaults to Decimal conversion at 10 places.
        # Preserve the native floating-point value for round-trip verification.
        prediction_table.c.churn_probability.type.asdecimal = False
        insert_chunks(connection, customer_table, customers.to_dict("records"), chunk_size)
        insert_chunks(connection, prediction_table, predictions.to_dict("records"), chunk_size)
        stored = connection.execute(select(prediction_table).where(
            prediction_table.c.model_version == version,
            prediction_table.c.prediction_source == "historical_test",
            prediction_table.c.source_record_key == "customer_risk_report.csv")).mappings().all()
        if len(stored) != len(historical):
            raise ValueError("Imported historical count does not match source; rolling back.")
        actual = pd.DataFrame(stored).set_index("customer_id").loc[historical.customer_id]
        if not np.allclose(actual.churn_probability.to_numpy(dtype=float), historical.churn_probability.to_numpy(dtype=float), atol=1e-15, rtol=0):
            raise ValueError("Stored probabilities differ from historical source; rolling back.")
        if connection.execute(text("SELECT COUNT(*) FROM predictions p LEFT JOIN customers c ON c.customer_id=p.customer_id WHERE c.customer_id IS NULL")).scalar_one():
            raise ValueError("Orphan predictions detected; rolling back.")
        return {"customers": connection.scalar(select(func.count()).select_from(customer_table)),
                "historical_test_imported": len(stored),
                "predictions_total": connection.scalar(select(func.count()).select_from(prediction_table)),
                "retention_actions": connection.execute(text("SELECT COUNT(*) FROM retention_actions")).scalar_one(),
                "model_version": version}


class PredictionRepository:
    """Persist application predictions separately from historical imports."""

    def __init__(self, engine):
        self.engine = engine

    def close(self):
        self.engine.dispose()

    def get_customer(self, customer_id):
        with self.engine.connect() as connection:
            record = connection.execute(text("SELECT * FROM customers WHERE customer_id=:id"), {"id": customer_id}).mappings().first()
            return dict(record) if record else None

    def save_predictions(self, records):
        from sqlalchemy import tuple_
        from utils.validators import InputValidationError
        if not records or any(row["prediction_source"] not in {"live", "batch"} for row in records):
            raise InputValidationError(["Only live or batch application predictions can be saved here."])
        with self.engine.begin() as connection:
            metadata = MetaData()
            customers = Table("customers", metadata, autoload_with=connection)
            predictions = Table("predictions", metadata, autoload_with=connection)
            predictions.c.churn_probability.type.asdecimal = False
            ids = list({row["customer_id"] for row in records})
            existing = set()
            for start in range(0, len(ids), 1000):
                existing.update(connection.scalars(select(customers.c.customer_id).where(customers.c.customer_id.in_(ids[start:start+1000]))))
            missing = set(ids) - existing
            if missing:
                raise InputValidationError([f"Cannot save: unknown customer IDs {sorted(missing)}"])
            output = []
            key_names = ["customer_id", "model_version", "prediction_source", "source_record_key"]
            for start in range(0, len(records), 1000):
                chunk = records[start:start+1000]
                statement = insert(predictions)
                # No overwrite on retry; the unique key also protects concurrent writers.
                connection.execute(statement.on_duplicate_key_update(prediction_id=predictions.c.prediction_id), chunk)
                keys = [tuple(row[name] for name in key_names) for row in chunk]
                saved = connection.execute(select(predictions).where(
                    tuple_(*(predictions.c[name] for name in key_names)).in_(keys))).mappings().all()
                by_key = {tuple(row[name] for name in key_names): row for row in saved}
                for row, key in zip(chunk, keys):
                    found = by_key[key]
                    if (not np.isclose(float(found["churn_probability"]), row["churn_probability"], atol=1e-12, rtol=0)
                            or found["predicted_churn"] != row["predicted_churn"]
                            or found["risk_category"] != row["risk_category"]):
                        raise InputValidationError(["Duplicate prediction key conflicts with stored output; transaction rolled back."])
                    output.append(dict(found))
            return output


class RetentionRepository:
    def __init__(self, engine):
        self.engine = engine

    def risk_records(self, sources):
        from sqlalchemy import bindparam
        query = text("""WITH ranked AS (
            SELECT p.*, ROW_NUMBER() OVER (
              PARTITION BY customer_id ORDER BY prediction_timestamp DESC, imported_at DESC, prediction_id DESC
            ) AS row_rank FROM predictions p WHERE prediction_source IN :sources
        ) SELECT r.*, c.region FROM ranked r JOIN customers c ON c.customer_id=r.customer_id
          WHERE r.row_rank=1 ORDER BY r.churn_probability DESC, r.customer_id""").bindparams(bindparam("sources", expanding=True))
        with self.engine.connect() as connection:
            return pd.read_sql(query, connection, params={"sources": list(sources)})

    def actions(self):
        with self.engine.connect() as connection:
            return pd.read_sql(text("""SELECT a.action_id, a.customer_id, a.prediction_id, a.action_type,
                a.status, a.notes, a.created_at, a.updated_at, a.completed_at, a.cancelled_at,
                p.prediction_source FROM retention_actions a
                LEFT JOIN predictions p ON p.prediction_id=a.prediction_id ORDER BY a.created_at DESC, a.action_id DESC"""), connection)

    def create_action(self, prediction_id, action_type, notes, action_key):
        from sqlalchemy.exc import IntegrityError
        with self.engine.begin() as connection:
            prediction = connection.execute(text("SELECT customer_id FROM predictions WHERE prediction_id=:id"), {"id": prediction_id}).mappings().first()
            if not prediction:
                raise ValueError("Selected prediction no longer exists.")
            # Serialize creates for the same customer, including across prediction versions.
            connection.execute(text("SELECT customer_id FROM customers WHERE customer_id=:id FOR UPDATE"), {"id": prediction["customer_id"]}).first()
            previous = connection.execute(text("SELECT * FROM retention_actions WHERE action_key=:key FOR UPDATE"), {"key": action_key}).mappings().first()
            if previous:
                if previous["prediction_id"] != prediction_id or previous["action_type"] != action_type or (previous["notes"] or "") != notes:
                    raise ValueError("This request key was already used for a different action.")
                return int(previous["action_id"])
            active = connection.execute(text("SELECT action_id FROM retention_actions WHERE customer_id=:customer AND action_type=:kind AND status IN ('planned','in_progress') FOR UPDATE"), {"customer": prediction["customer_id"], "kind": action_type}).first()
            if active:
                raise ValueError("An active action of this type already exists for this customer.")
            now = datetime.now(timezone.utc).replace(tzinfo=None)
            result = connection.execute(text("""INSERT INTO retention_actions
                (customer_id,prediction_id,action_key,action_type,status,notes,created_at,updated_at)
                VALUES (:customer,:prediction,:key,:kind,'planned',:notes,:now,:now)"""),
                {"customer": prediction["customer_id"], "prediction": prediction_id, "key": action_key,
                 "kind": action_type, "notes": notes, "now": now})
            return result.lastrowid

    def update_action(self, action_id, status, notes, expected_updated_at):
        allowed = {"planned": {"planned", "in_progress", "completed", "cancelled"},
                   "in_progress": {"in_progress", "completed", "cancelled"},
                   "completed": {"completed"}, "cancelled": {"cancelled"}}
        with self.engine.begin() as connection:
            row = connection.execute(text("SELECT * FROM retention_actions WHERE action_id=:id FOR UPDATE"), {"id": action_id}).mappings().first()
            if not row:
                raise ValueError("Action no longer exists.")
            if row["updated_at"] != expected_updated_at:
                raise ValueError("Action changed since it was loaded. Refresh before editing.")
            if status not in allowed[row["status"]]:
                raise ValueError("Invalid status transition. Completed and Cancelled actions cannot be reopened.")
            now = datetime.now(timezone.utc).replace(tzinfo=None)
            connection.execute(text("""UPDATE retention_actions SET status=:status, notes=:notes, updated_at=:now,
                completed_at=:completed, cancelled_at=:cancelled WHERE action_id=:id"""),
                {"status": status, "notes": notes, "now": now, "id": action_id,
                 "completed": row["completed_at"] or (now if status == "completed" else None),
                 "cancelled": row["cancelled_at"] or (now if status == "cancelled" else None)})
