import io
from unittest.mock import Mock, patch
import pandas as pd
import pytest
from sqlalchemy.exc import OperationalError
from streamlit.testing.v1 import AppTest
from database.connection import get_engine
from database.repository import PredictionRepository
from utils.csv_io import read_customer_csv, export_csv
from utils.validators import InputValidationError


def test_csv_parser_and_safe_export():
    for content in [b"", b"age,age\n1,1", b"\xff"]:
        with pytest.raises(InputValidationError):
            read_customer_csv(content)
    original = pd.DataFrame({"note": ["=1+1", " @SUM(A1)", "normal"], "amount": [-1, 2, 3]})
    exported = pd.read_csv(io.BytesIO(export_csv(original)))
    assert exported.note.tolist() == ["'=1+1", "' @SUM(A1)", "normal"]
    assert exported.amount.tolist() == [-1,2,3]
    assert original.note.iloc[0] == "=1+1"


def test_customer_lookup_parameterization():
    engine = get_engine()
    try:
        assert PredictionRepository(engine).get_customer("' OR 1=1 --") is None
    finally:
        engine.dispose()


@pytest.mark.parametrize("module,function", [("single_prediction", "service"), ("batch_prediction", "service")])
def test_prediction_pages_missing_model(module, function):
    with patch(f"ui.{module}.{function}", side_effect=FileNotFoundError("Missing model artifact")):
        app = AppTest.from_string(f"from ui.{module} import render; render()").run()
    assert not app.exception
    assert any("Unable to complete" in x.value for x in app.markdown)


@pytest.mark.parametrize("module,function", [("risk_intelligence", "risk_selector"), ("retention_management", "retention_service")])
def test_remaining_pages_database_failure(module, function):
    with patch(f"ui.{module}.{function}", side_effect=OperationalError("",{},Exception("private"))):
        app = AppTest.from_string(f"from ui.{module} import render; render()").run()
    assert not app.exception
    assert "private" not in " ".join(x.value for x in app.markdown)


def test_retention_form_keeps_original_version():
    old = pd.Timestamp("2026-12-01 12:00:00")
    actions = pd.DataFrame([dict(action_id=1,customer_id="FS100000",prediction_id=1,action_type="Payment support",status="planned",notes="Original",created_at=old,updated_at=old,completed_at=None,cancelled_at=None,prediction_source="live")])
    service = Mock()
    service.repository.actions.return_value = actions
    with patch("ui.retention_management.retention_service", return_value=service), patch("ui.retention_management.risk_selector", return_value=pd.DataFrame(columns=["customer_id"])):
        app = AppTest.from_string("from ui.retention_management import render; render()").run()
        newer = actions.copy()
        newer.loc[0,"updated_at"] = old + pd.Timedelta(seconds=1)
        service.repository.actions.return_value = newer
        service.update.side_effect = ValueError("Action changed since it was loaded")
        app.selectbox[1].set_value("In Progress")
        app.button[-1].click().run()
        assert not app.exception
        assert service.update.call_args.args[3] == old.to_pydatetime()
        assert any("Action changed" in x.value for x in app.markdown)
