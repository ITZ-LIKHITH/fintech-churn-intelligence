from datetime import datetime, timezone
from unittest.mock import patch

import pandas as pd
from sqlalchemy.exc import OperationalError
from streamlit.testing.v1 import AppTest

from database.connection import ROOT
from ui.data import overview_data


def test_overview_real_database():
    overview_data.clear()
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert not app.exception
    assert app.title[0].value == "Executive Overview"
    metrics = {item.label: item.value for item in app.metric}
    assert metrics["Customers"] == "100,000"
    assert metrics["Test customers"] == "20,000"
    assert metrics["Outside this test cohort"] == "80,000"
    assert metrics["Actual churn rate"] == "5.00%"
    assert metrics["ROC-AUC"] == "0.7389"
    assert len(app.get("plotly_chart")) == 2
    app.button[0].click().run()
    assert not app.exception


def test_database_error_state():
    with patch("ui.overview.overview_data", side_effect=OperationalError("", {}, Exception("secret connection details"))):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert not app.exception
    messages = " ".join(item.value for item in app.markdown)
    assert "Database data unavailable" in messages
    assert "secret connection details" not in messages
    assert len(app.metric) == 0


def test_empty_state():
    data = {"customers": {"total": 0, "churned": 0}, "cohort": {"total": 0},
            "risks": pd.DataFrame(), "regions": pd.DataFrame(),
            "sources": pd.DataFrame(), "loaded_at": datetime.now(timezone.utc)}
    with patch("ui.overview.overview_data", return_value=data):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert not app.exception
    messages = " ".join(item.value for item in app.markdown)
    assert "No customer data" in messages
    assert "No historical test predictions" in messages
