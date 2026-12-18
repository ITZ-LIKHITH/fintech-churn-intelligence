import json
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from services.model_service import ModelService, ModelVerificationError, ROOT, read_csv


@pytest.fixture
def service():
    return ModelService()


@pytest.fixture
def customers():
    return pd.read_csv(ROOT / "data/cleaned_fintech_customers.csv", nrows=5)


def test_real_model_and_feature_selection(service, customers):
    normal = service.predict(customers)
    shuffled = service.predict(customers[customers.columns[::-1]])
    pd.testing.assert_frame_equal(normal, shuffled)
    assert normal.churn_probability.between(0, 1).all()
    assert not service.compatibility_warnings


def test_threshold_boundaries(service, customers):
    p = np.array([0, 0.065, 0.13, 1, 0.0649])
    service.model = Mock()
    service.model.predict_proba.return_value = np.column_stack([1-p, p])
    result = service.predict(customers)
    assert result.predicted_churn.tolist() == [0, 0, 1, 1, 0]
    assert result.risk_category.tolist() == ["Low Risk", "Medium Risk", "High Risk", "High Risk", "Low Risk"]
    assert list(service.model.predict_proba.call_args.args[0].columns) == service.features


@pytest.mark.parametrize("value", [np.nan, np.inf, -0.1, 1.1])
def test_invalid_probabilities(service, customers, value):
    service.model = Mock()
    service.model.predict_proba.return_value = np.full((5, 2), value)
    with pytest.raises(ModelVerificationError, match="Invalid probability"):
        service.predict(customers)


def test_missing_features(service, customers):
    with pytest.raises(ModelVerificationError, match="Missing features"):
        service.predict(customers.drop(columns=service.features[0]))


def test_historical_alignment_and_mismatch(service, customers):
    saved = service.predict(customers)
    saved.insert(0, "customer_id", customers.customer_id)
    saved = saved.iloc[::-1]
    comparison = service.compare_historical(customers, saved)
    assert comparison.matches.all()
    saved = saved.copy()
    saved.iloc[0, saved.columns.get_loc("churn_probability")] = 1
    comparison = service.compare_historical(customers, saved)
    assert (~comparison.matches).sum() == 1


def test_missing_and_duplicate_ids(service, customers):
    saved = pd.DataFrame({"customer_id": ["absent"], "churn_probability": [0.1]})
    with pytest.raises(ModelVerificationError, match="absent from dataset"):
        service.compare_historical(customers, saved)
    with pytest.raises(ModelVerificationError, match="duplicate"):
        service.compare_historical(pd.concat([customers, customers]), saved)


def test_model_feature_order_rejected(tmp_path, monkeypatch):
    (tmp_path / "models").mkdir()
    config = json.loads((ROOT / "models/model_config.json").read_text())
    (tmp_path / "models/model_config.json").write_text(json.dumps(config))
    model = Mock()
    model.feature_names_in_ = config["selected_features"][::-1]
    monkeypatch.setattr("services.model_service.joblib.load", lambda path: model)
    with pytest.raises(ModelVerificationError, match="feature names/order"):
        ModelService(tmp_path)


def test_missing_artifacts(tmp_path):
    with pytest.raises(ModelVerificationError, match="configuration"):
        ModelService(tmp_path)
    with pytest.raises(ModelVerificationError, match="Cannot read CSV"):
        read_csv(tmp_path / "missing.csv")
