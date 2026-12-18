from contextlib import contextmanager
from datetime import datetime, timedelta
import uuid

import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from streamlit.testing.v1 import AppTest

from database.connection import get_engine
from database.repository import RetentionRepository
from services.retention_service import RetentionService, filter_risks


@pytest.fixture
def context():
    engine = get_engine()
    with engine.connect() as connection:
        transaction = connection.begin()
        class Adapter:
            @contextmanager
            def begin(self):
                with connection.begin_nested():
                    yield connection
            @contextmanager
            def connect(self):
                yield connection
        service = RetentionService(RetentionRepository(Adapter()))
        try:
            yield service, connection
        finally:
            transaction.rollback()
    engine.dispose()


def test_action_lifecycle_duplicates_and_timestamps(context):
    service, conn = context
    prediction = int(conn.scalar(text("SELECT MIN(prediction_id) FROM predictions")))
    key = uuid.uuid4().hex
    action = service.create(prediction, "Personalized outreach", "Initial note", key)
    assert service.create(prediction, "Personalized outreach", "Initial note", key) == action
    with pytest.raises(ValueError, match="active action"):
        service.create(prediction, "Personalized outreach", "Again", uuid.uuid4().hex)
    def current():
        return conn.execute(text("SELECT * FROM retention_actions WHERE action_id=:id"), {"id": action}).mappings().one()
    row = current()
    assert row["status"] == "planned" and row["created_at"] and row["updated_at"]
    old_time = row["updated_at"]
    service.update(action, "In Progress", "Contact attempted", old_time)
    with pytest.raises(ValueError, match="changed since"):
        service.update(action, "Completed", "Stale", old_time)
    service.update(action, "Completed", "Finished", current()["updated_at"])
    done = current()
    assert done["completed_at"] and done["cancelled_at"] is None
    with pytest.raises(ValueError, match="Invalid status transition"):
        service.update(action, "Pending", "Reopen", done["updated_at"])
    service.update(action, "Completed", "Corrected note", done["updated_at"])
    assert current()["completed_at"] == done["completed_at"]
    followup = service.create(prediction, "Personalized outreach", "Follow-up", uuid.uuid4().hex)
    timestamp = conn.scalar(text("SELECT updated_at FROM retention_actions WHERE action_id=:id"), {"id": followup})
    service.update(followup, "Cancelled", "Not needed", timestamp)
    assert conn.scalar(text("SELECT cancelled_at FROM retention_actions WHERE action_id=:id"), {"id": followup})
    with pytest.raises(ValueError, match="no longer exists"):
        service.create(999999999, "Payment support", "", uuid.uuid4().hex)


def test_database_unique_active_action(context):
    service, conn = context
    prediction = int(conn.scalar(text("SELECT MIN(prediction_id) FROM predictions")))
    action = service.create(prediction, "Payment support", "", uuid.uuid4().hex)
    with pytest.raises(IntegrityError):
        with conn.begin_nested():
            conn.execute(text("""INSERT INTO retention_actions (customer_id,prediction_id,action_key,action_type,status,created_at)
                SELECT customer_id,prediction_id,:key,action_type,'planned',UTC_TIMESTAMP() FROM retention_actions WHERE action_id=:id"""), {"key": uuid.uuid4().hex, "id": action})


def test_latest_before_risk_filter_and_source_separation(context):
    service, conn = context
    customer = conn.scalar(text("SELECT customer_id FROM predictions LIMIT 1"))
    for offset, probability, risk in [(0, 0.8, "High Risk"), (1, 0.02, "Low Risk")]:
        conn.execute(text("""INSERT INTO predictions (customer_id,model_version,prediction_source,source_record_key,
            prediction_timestamp,imported_at,churn_probability,predicted_churn,risk_category,
            classification_threshold,medium_risk_threshold,high_risk_threshold)
            VALUES (:customer,'test-only','live',:key,:time,:time,:p,:class,:risk,0.13,0.065,0.13)"""),
            {"customer": customer, "key": uuid.uuid4().hex, "time": datetime(2030,1,1)+timedelta(seconds=offset),
             "p": probability, "class": int(probability >= 0.13), "risk": risk})
    current = service.risks(["live", "batch"])
    selected = current.loc[current.customer_id == customer]
    assert len(selected) == 1 and selected.risk_category.iloc[0] == "Low Risk"
    assert filter_risks(selected, ["High Risk"], selected.region.tolist(), (0,1)).empty
    history = service.risks(["historical_test"])
    assert set(history.prediction_source) == {"historical_test"}
    assert history.customer_id.is_unique
    with pytest.raises(ValueError, match="separately"):
        service.risks(["historical_test", "live"])


def test_risk_and_retention_pages():
    risk = AppTest.from_string("from ui.risk_intelligence import render; render()", default_timeout=30).run()
    assert not risk.exception
    risk.radio[0].set_value("Historical test predictions").run()
    assert not risk.exception
    assert sum(int(metric.value.replace(',', '')) for metric in risk.metric) == 20000
    assert len(risk.dataframe[0].value) == 20000
    risk.multiselect[0].set_value([]).run()
    assert not risk.exception
    assert len(risk.dataframe[0].value) == 0
    page = AppTest.from_string("from ui.retention_management import render; render()", default_timeout=30).run()
    assert not page.exception
    assert page.metric[-1].value == "N/A"
    page.radio[0].set_value("Historical test predictions").run()
    page.text_input[0].set_value("FS102281").run()
    assert not page.exception
    page.button[0].click().run()
    assert any("Confirmation required" in item.value for item in page.markdown)
