"""Unit tests plus read-only integration checks enabled with RUN_MYSQL_TESTS=1."""
import json
import os

import pandas as pd
import pytest
from sqlalchemy import text

from database.connection import ROOT, database_url, get_engine, check_connection
from database.repository import validate_frames


@pytest.fixture
def frames():
    customers = pd.read_csv(ROOT / "data/cleaned_fintech_customers.csv")
    history = pd.read_csv(ROOT / "outputs/customer_risk_report.csv")
    config = json.loads((ROOT / "models/model_config.json").read_text())
    return customers, history, config


def test_connection_url(monkeypatch):
    monkeypatch.setattr("database.connection.load_dotenv", lambda *a, **k: None)
    for key, value in {"DB_USER": "test", "DB_PASSWORD": "test@:/#", "DB_NAME": "fintech_churn_db", "DB_PORT": "3306"}.items():
        monkeypatch.setenv(key, value)
    url = database_url()
    assert url.password == "test@:/#"
    assert url.drivername == "mysql+pymysql"
    assert url.database == "fintech_churn_db"
    assert database_url(server_only=True).database is None
    monkeypatch.setenv("DB_PORT", "invalid")
    with pytest.raises(ValueError, match="DB_PORT"):
        database_url()


def test_missing_credentials(monkeypatch):
    monkeypatch.setattr("database.connection.load_dotenv", lambda *a, **k: None)
    monkeypatch.delenv("DB_USER", raising=False)
    with pytest.raises(ValueError, match="DB_USER"):
        database_url()


def test_actual_csv_validation(frames):
    validate_frames(*frames)


@pytest.mark.parametrize("problem", ["duplicate", "orphan", "probability", "label", "risk"])
def test_invalid_import_rejected(frames, problem):
    customers, history, config = frames
    if problem == "duplicate":
        history.loc[1, "customer_id"] = history.loc[0, "customer_id"]
    elif problem == "orphan":
        history.loc[0, "customer_id"] = "MISSING"
    elif problem == "probability":
        history.loc[0, "churn_probability"] = float("inf")
    elif problem == "label":
        history.loc[0, "actual_churn"] = 1 - history.loc[0, "actual_churn"]
    else:
        history.loc[0, "risk_category"] = "Wrong"
    with pytest.raises(ValueError):
        validate_frames(customers, history, config)


@pytest.mark.skipif(os.getenv("RUN_MYSQL_TESTS") != "1", reason="Set RUN_MYSQL_TESTS=1 after importing data")
def test_mysql_import_and_constraints():
    from sqlalchemy.exc import IntegrityError
    engine = get_engine()
    try:
        assert check_connection(engine)
        with engine.connect() as conn:
            assert conn.scalar(text("SELECT COUNT(*) FROM customers")) == 100000
            assert conn.scalar(text("SELECT COUNT(*) FROM predictions WHERE prediction_source='historical_test'")) == 20000
            assert conn.scalar(text("SELECT COUNT(*) FROM predictions WHERE prediction_source='historical_test' AND prediction_timestamp IS NOT NULL")) == 0
            conn.rollback()
            transaction = conn.begin()
            try:
                with pytest.raises(IntegrityError):
                    conn.execute(text("INSERT INTO retention_actions (customer_id, action_key, action_type, created_at) VALUES ('MISSING', 'test-rollback-only', 'test', UTC_TIMESTAMP())"))
            finally:
                transaction.rollback()
            transaction = conn.begin()
            try:
                prediction = conn.execute(text("SELECT prediction_id, customer_id FROM predictions LIMIT 1")).one()
                other = conn.execute(text("SELECT customer_id FROM customers WHERE customer_id != :id LIMIT 1"), {"id": prediction.customer_id}).scalar_one()
                with pytest.raises(IntegrityError):
                    conn.execute(text("INSERT INTO retention_actions (customer_id, prediction_id, action_key, action_type, created_at) VALUES (:customer, :prediction, 'test-mismatched-owner', 'test', UTC_TIMESTAMP())"), {"customer": other, "prediction": prediction.prediction_id})
            finally:
                transaction.rollback()
    finally:
        engine.dispose()


@pytest.mark.skipif(os.getenv("RUN_MYSQL_TESTS") != "1", reason="Set RUN_MYSQL_TESTS=1 after importing data")
def test_mysql_idempotent_import():
    from database.repository import import_data
    engine = get_engine()
    snapshot_sql = text("SELECT prediction_id, customer_id, imported_at, churn_probability FROM predictions ORDER BY prediction_id")
    try:
        with engine.connect() as connection:
            before = connection.execute(snapshot_sql).all()
        assert len(before) >= 20000
        result = import_data(engine)
        with engine.connect() as connection:
            after = connection.execute(snapshot_sql).all()
        assert before == after
        assert result["customers"] == 100000
        assert result["predictions_total"] == len(before)
    finally:
        engine.dispose()
