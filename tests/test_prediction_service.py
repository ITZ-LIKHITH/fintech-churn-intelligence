import io
import os
from contextlib import contextmanager
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import text

from services.model_service import ROOT, ModelService
from services.prediction_service import PredictionService
from utils.validators import InputValidationError


@pytest.fixture
def service():
    return PredictionService(repository=Mock())


@pytest.fixture
def records():
    return pd.read_csv(ROOT / "data/cleaned_fintech_customers.csv", nrows=3)


def test_manual_and_batch_no_save(service, records):
    batch = service.predict_batch(records)
    manual = service.predict_manual(records.iloc[0].to_dict())
    assert batch.churn_probability.between(0, 1).all()
    assert manual.churn_probability.iloc[0] == pytest.approx(batch.churn_probability.iloc[0])
    assert batch.customer_id.tolist() == records.customer_id.tolist()
    assert batch.recommended_action.notna().all()
    assert not batch.saved.any()
    service.repository.save_predictions.assert_not_called()


def test_existing_customer(service, records):
    service.repository.get_customer.return_value = records.iloc[0].to_dict()
    assert len(service.predict_customer(records.customer_id.iloc[0])) == 1
    service.repository.get_customer.return_value = None
    with pytest.raises(InputValidationError, match="not found"):
        service.predict_customer("UNKNOWN")


def test_missing_features(service, records):
    with pytest.raises(InputValidationError, match="Missing required features"):
        service.predict_batch(records.drop(columns=[service.model_service.features[0]]))


@pytest.mark.parametrize("column,value", [("region", "Invalid"), ("age", -1), ("age", 1.5),
    ("age", 126), ("annual_income_inr", float("inf")), ("monthly_transactions", "bad"),
    ("auto_save_enabled", 2), ("app_plan", None)])
def test_invalid_rows(service, records, column, value):
    records[column] = records[column].astype(object)
    records.loc[1, column] = value
    with pytest.raises(InputValidationError, match=f"Row 2, {column}"):
        service.predict_batch(records, save=True)
    service.repository.save_predictions.assert_not_called()


def test_boundaries_and_feature_isolation(service, records):
    config = service.model_service.config
    # Deliberately different configured thresholds prove there are no service constants.
    config.update(classification_threshold=0.4, medium_risk_threshold=0.2, high_risk_threshold=0.6)
    probabilities = np.array([0.2, 0.4, 0.6])
    model = Mock()
    model.predict_proba.return_value = np.column_stack([1-probabilities, probabilities])
    service.model_service.model = model
    result = service.predict_batch(records)
    assert result.predicted_churn.tolist() == [0, 1, 1]
    assert result.risk_category.tolist() == ["Medium Risk", "Medium Risk", "High Risk"]
    model.predict_proba.assert_called_once()
    assert list(model.predict_proba.call_args.args[0].columns) == service.model_service.features


def test_csv_and_duplicate_rejection(service, records):
    result = service.predict_csv(io.BytesIO(records.to_csv(index=False).encode()))
    assert len(result) == 3
    with pytest.raises(InputValidationError, match="Duplicate CSV"):
        service.predict_csv(io.StringIO("age,age\n1,1"))
    records.loc[1, "customer_id"] = records.loc[0, "customer_id"]
    with pytest.raises(InputValidationError, match="duplicate ID"):
        service.predict_batch(records)


def test_save_requires_id_and_explicit_boolean(service, records):
    with pytest.raises(InputValidationError, match="requires a customer_id"):
        service.predict_batch(records.drop(columns="customer_id"), save=True)
    with pytest.raises(InputValidationError, match="True or False"):
        service.predict_batch(records, save="yes")


def test_categories_derived_from_csv(service, records):
    reference = pd.read_csv(ROOT / "data/cleaned_fintech_customers.csv")
    for name, values in service.validator.categories.items():
        assert set(values) == set(reference[name].unique())


@pytest.mark.skipif(os.getenv("RUN_MYSQL_TESTS") != "1", reason="Requires local MySQL")
def test_mysql_saving_idempotency_and_atomicity(records):
    from database.connection import get_engine
    from database.repository import PredictionRepository
    engine = get_engine()
    with engine.connect() as connection:
        outer = connection.begin()

        class TransactionEngine:
            @contextmanager
            def begin(self):
                with connection.begin_nested():
                    yield connection

        repository = PredictionRepository(TransactionEngine())
        service = PredictionService(repository=repository)
        try:
            before = connection.scalar(text("SELECT COUNT(*) FROM predictions"))
            first = service.predict_batch(records, save=True)
            repeated = service.predict_batch(records, save=True)
            assert first.prediction_id.tolist() == repeated.prediction_id.tolist()
            assert first.prediction_timestamp.tolist() == repeated.prediction_timestamp.tolist()
            assert connection.scalar(text("SELECT COUNT(*) FROM predictions")) == before + 3
            assert first.saved.all()
            records.loc[1, "customer_id"] = "UNKNOWN"
            with pytest.raises(InputValidationError, match="unknown customer"):
                service.predict_batch(records, save=True)
            assert connection.scalar(text("SELECT COUNT(*) FROM predictions")) == before + 3
        finally:
            outer.rollback()
    engine.dispose()
