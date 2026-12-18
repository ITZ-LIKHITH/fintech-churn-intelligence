import io
from unittest.mock import patch

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from database.connection import ROOT
from services.prediction_service import PredictionService
from ui.prediction_common import prepare_batch
from utils.validators import InputValidationError


@pytest.fixture
def records():
    return pd.read_csv(ROOT / "data/cleaned_fintech_customers.csv", nrows=3)


def test_partial_batch_preserves_rows(records):
    records.loc[1, "region"] = "Unsupported"
    preview = prepare_batch(records.to_csv(index=False).encode(), PredictionService())
    assert preview["positions"] == [1, 3]
    assert preview["predictions"].row_number.tolist() == [1, 3]
    assert preview["errors"].row_number.tolist() == [2]
    assert preview["invalid"].customer_id.tolist() == [records.customer_id.iloc[1]]
    with pytest.raises(InputValidationError, match="Missing required"):
        prepare_batch(b"age\n20\n", PredictionService())


def test_single_existing_and_manual():
    app = AppTest.from_string("from ui.single_prediction import render; render()", default_timeout=30).run()
    app.text_input[0].set_value("FS100000")
    app.button[0].click().run()
    assert not app.exception
    assert app.metric[0].value == "4.29%"
    assert app.button[1].disabled
    assert any("23.70%" in item.value for item in app.markdown)
    app.radio[0].set_value("Manual features").run()
    assert len(app.selectbox) + len(app.number_input) == 14
    app.button[0].click().run()
    assert not app.exception
    assert any("Preview only" in item.value for item in app.caption)


def test_batch_page_mixed_rows_and_confirmation(records):
    records.loc[1, "app_plan"] = "Invalid"
    upload = io.BytesIO(records.to_csv(index=False).encode())
    with patch("ui.batch_prediction.st.file_uploader", return_value=upload):
        app = AppTest.from_string("from ui.batch_prediction import render; render()", default_timeout=30).run()
        app.button[0].click().run()
        assert not app.exception
        assert [metric.value for metric in app.metric] == ["3", "2", "1"]
        assert len(app.get("plotly_chart")) == 1
        assert app.button[1].disabled
        app.multiselect[0].set_value([]).run()
        assert not app.exception
        assert len(app.dataframe[-1].value) == 0
        with patch("ui.batch_prediction.eligible_ids", return_value=set()):
            app.checkbox[0].check().run()
            assert not app.button[1].disabled
            app.button[1].click().run()
            assert not app.exception
            assert any("Nothing saved" in item.value for item in app.markdown)


def test_batch_no_valid_rows(records):
    records["region"] = "Invalid"
    with patch("ui.batch_prediction.st.file_uploader", return_value=io.BytesIO(records.to_csv(index=False).encode())):
        app = AppTest.from_string("from ui.batch_prediction import render; render()", default_timeout=30).run()
        app.button[0].click().run()
        assert not app.exception
        assert app.metric[1].value == "0"
        assert not app.checkbox
        assert any("No valid rows" in item.value for item in app.markdown)



def test_confirmed_batch_save_calls_service_once(records):
    original = PredictionService.predict_batch
    writes = []

    def predict(self, frame, *, save=False):
        result = original(self, frame, save=False)
        if save:
            writes.append(frame.copy())
            result["prediction_id"] = list(range(1, len(result) + 1))
            result["saved"] = True
        return result

    with patch("ui.batch_prediction.st.file_uploader", return_value=io.BytesIO(records.to_csv(index=False).encode())), \
            patch("ui.batch_prediction.eligible_ids", return_value={records.customer_id.iloc[0]}), \
            patch.object(PredictionService, "predict_batch", predict):
        app = AppTest.from_string("from ui.batch_prediction import render; render()", default_timeout=30).run()
        app.button[0].click().run()
        assert not writes
        app.checkbox[0].check().run()
        assert not writes
        app.button[1].click().run()
        assert not app.exception
        assert len(writes) == 1
        assert writes[0].customer_id.tolist() == [records.customer_id.iloc[0]]
        assert any("Predictions saved" in item.value for item in app.markdown)
