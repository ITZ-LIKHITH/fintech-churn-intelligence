"""Read-only cached resources and overview queries. Never decorate writes."""
import hashlib
import json
from datetime import datetime, timezone

import pandas as pd
import streamlit as st
from sqlalchemy import text

from database.connection import ROOT, get_engine
from services.model_service import ModelService


@st.cache_resource(show_spinner=False)
def database_engine():
    return get_engine()


@st.cache_resource(show_spinner=False)
def load_model(model_signature, config_signature):
    """Shared inference-only model; callers must not mutate it."""
    return ModelService(ROOT)


def cached_model():
    return load_model((ROOT / "models/best_model.joblib").stat().st_mtime_ns,
                      (ROOT / "models/model_config.json").stat().st_mtime_ns)


def artifact_version():
    return "sha256:" + hashlib.sha256((ROOT / "models/best_model.joblib").read_bytes()).hexdigest()


@st.cache_data(ttl=60, show_spinner=False)
def overview_data(model_version):
    # Restrict to one model/report so repeated historical cohorts are not double-counted.
    scope = "prediction_source='historical_test' AND model_version=:version AND source_record_key='customer_risk_report.csv'"
    with database_engine().connect() as connection:
        customers = dict(connection.execute(text("SELECT COUNT(*) AS total, COALESCE(SUM(churn_90d),0) AS churned FROM customers")).mappings().one())
        cohort = dict(connection.execute(text(f"SELECT COUNT(*) AS total, COUNT(DISTINCT customer_id) AS unique_customers, COALESCE(SUM(actual_churn),0) AS churned, COALESCE(SUM(predicted_churn),0) AS flagged FROM predictions WHERE {scope}"), {"version": model_version}).mappings().one())
        risks = pd.read_sql(text(f"SELECT risk_category, COUNT(*) AS customers FROM predictions WHERE {scope} GROUP BY risk_category"), connection, params={"version": model_version})
        regions = pd.read_sql(text("SELECT region, COUNT(*) AS customers, AVG(churn_90d) AS churn_rate FROM customers GROUP BY region ORDER BY customers DESC"), connection)
        sources = pd.read_sql(text("SELECT prediction_source, COUNT(*) AS records FROM predictions GROUP BY prediction_source"), connection)
    return {"customers": customers, "cohort": cohort, "risks": risks, "regions": regions,
            "sources": sources, "loaded_at": datetime.now(timezone.utc)}


def evaluation_data():
    config = json.loads((ROOT / "models/model_config.json").read_text())
    metrics = pd.read_csv(ROOT / "outputs/final_model_performance.csv")
    if len(metrics) != 1:
        raise ValueError("Expected one final-model evaluation row.")
    row = metrics.iloc[0]
    for name, value in config["test_metrics"].items():
        if abs(float(row[name]) - value) > 1e-10:
            raise ValueError("Evaluation report and model configuration disagree.")
    if abs(float(row["Threshold"]) - config["classification_threshold"]) > 1e-10:
        raise ValueError("Evaluation threshold differs from configuration.")
    return config, row


@st.cache_data(ttl=60, show_spinner=False)
def analytics_customers():
    from services.analytics_service import load_customers
    return load_customers(database_engine())
