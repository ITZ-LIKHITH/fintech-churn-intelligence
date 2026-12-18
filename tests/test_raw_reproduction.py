import joblib
import pandas as pd
import pytest
from services.model_service import ModelService, ModelVerificationError, load_raw_test_records, verify_original_test, ROOT


def test_exact_original_reproduction_with_shuffled_report():
    model = ModelService()
    historical = pd.read_csv(ROOT / "outputs/customer_risk_report.csv").sample(frac=1, random_state=42)
    result = verify_original_test(model, historical)
    assert len(result) == 20000
    assert result[["matches", "class_matches", "risk_matches", "label_matches"]].all().all()
    assert model.features == list(model.model.feature_names_in_)
    assert not set(model.features) & {"customer_id", "churn_90d", "risk_segment"}
    assert model.config["classification_threshold"] == 0.13
    assert model.config["medium_risk_threshold"] == 0.065
    assert model.config["high_risk_threshold"] == 0.13
    assert type(model.model).__name__ == "CalibratedClassifierCV"
    for calibrated in model.model.calibrated_classifiers_:
        assert type(calibrated.estimator.named_steps["classifier"]).__name__ == "LogisticRegression"
        assert "preprocessor" in calibrated.estimator.named_steps


def test_raw_id_alignment_uses_indexes(monkeypatch):
    prepared = {"X_test_raw": pd.DataFrame({"age": [20, 30]}, index=[7, 9]),
                "test_customer_ids": pd.Series(["B", "A"], index=[9, 7]),
                "y_test": pd.Series([1, 0], index=[9, 7])}
    monkeypatch.setattr(joblib, "load", lambda path: prepared)
    result = load_raw_test_records()
    assert result.customer_id.tolist() == ["A", "B"]
    assert result.churn_90d.tolist() == [0, 1]
    prepared["test_customer_ids"] = pd.Series(["A", "A"], index=[7, 9])
    with pytest.raises(ModelVerificationError, match="unique"):
        load_raw_test_records()


def test_missing_prepared_file(tmp_path):
    with pytest.raises(ModelVerificationError, match="raw test inputs"):
        load_raw_test_records(tmp_path)



def test_incomplete_historical_report():
    with pytest.raises(ModelVerificationError, match="required columns"):
        verify_original_test(ModelService(), pd.DataFrame({"customer_id": ["A"]}))
