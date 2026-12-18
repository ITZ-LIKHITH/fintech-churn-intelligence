"""Shared prediction UI resources; writes are never cached."""

import pandas as pd
import streamlit as st
from sqlalchemy import bindparam, text
from sqlalchemy.exc import SQLAlchemyError

from services.prediction_service import PredictionService
from ui.data import cached_model, database_engine
from ui.components import notice
from utils.validators import InputValidationError, partition_valid_rows


def service():
    model = cached_model()
    if "prediction_ui_service" not in st.session_state or st.session_state.prediction_ui_service.model_service is not model:
        st.session_state.prediction_ui_service = PredictionService(model_service=model)
    return st.session_state.prediction_ui_service


def limitation(model):
    recall = model.config["test_metrics"]["Recall"]
    notice("Understand the estimate", f"Historical test recall is {recall:.2%}: the model misses many customers who churn. Predictions are estimates, not guarantees. A low-risk result does not rule out churn. Use human review before taking action.")
    st.caption(f"Classification threshold: {model.config['classification_threshold']:g}. Model preprocessing is applied inside the saved pipeline.")


def show_failure(exc):
    if isinstance(exc, SQLAlchemyError):
        notice("Database unavailable", "Check the MySQL connection and retry. No save confirmation was received.")
    else:
        notice("Unable to complete prediction", str(exc))


def eligible_ids(records):
    if "customer_id" not in records:
        return set()
    ids = records.customer_id.dropna().unique().tolist()
    found = set()
    query = text("SELECT customer_id FROM customers WHERE customer_id IN :ids").bindparams(bindparam("ids", expanding=True))
    with database_engine().connect() as connection:
        for start in range(0, len(ids), 1000):
            found.update(connection.scalars(query, {"ids": ids[start:start+1000]}))
    return found


def read_upload(content):
    from utils.csv_io import read_customer_csv
    return read_customer_csv(content)


def prepare_batch(content, predictor):
    records = read_upload(content)
    valid, errors, positions = partition_valid_rows(records, predictor.validator)
    predictions = predictor.predict_batch(valid) if len(valid) else pd.DataFrame()
    if len(predictions):
        predictions["row_number"] = positions
    invalid = records.iloc[sorted(set(errors.row_number.astype(int)-1))].copy() if len(errors) else records.iloc[:0].copy()
    if len(invalid):
        invalid["input_row_number"] = invalid.index + 1
    return {"valid": valid, "errors": errors, "invalid": invalid, "positions": positions, "predictions": predictions, "total": len(records)}
