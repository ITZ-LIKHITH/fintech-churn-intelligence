import io
from unittest.mock import patch

import pandas as pd
import pytest
from sqlalchemy.exc import OperationalError
from streamlit.testing.v1 import AppTest

from services.analytics_service import filter_customers, summary, analysis_groups, customer_csv
from ui.data import analytics_customers

SCRIPT = "from ui.customer_analytics import render; render()"


def test_real_service_totals_and_groups():
    customers = analytics_customers()
    assert summary(customers) == {"count": 100000, "churned": 5000, "churn_rate": 0.05}
    for group in analysis_groups(customers).values():
        assert group.customers.sum() == 100000
        assert group.churned.sum() == 5000
        assert (group.churn_rate * group.customers).sum() == pytest.approx(5000)
    filters = {name: [customers.iloc[0][name]] for name in ["region", "employment_type", "app_plan"]}
    selected = filter_customers(customers, filters)
    assert 0 < len(selected) < len(customers)
    for name, values in filters.items():
        assert selected[name].isin(values).all()
    exported = pd.read_csv(io.BytesIO(customer_csv(selected)))
    assert exported.customer_id.tolist() == selected.customer_id.tolist()
    assert list(exported.columns) == list(selected.columns)
    empty = filter_customers(customers, {"region": []})
    assert summary(empty)["churn_rate"] is None


def test_analytics_page_filters_and_empty():
    app = AppTest.from_string(SCRIPT, default_timeout=40).run()
    assert not app.exception
    assert app.metric[0].value == "100,000"
    assert app.metric[2].value == "5.00%"
    assert len(app.get("plotly_chart")) == 11
    region = app.multiselect[0].options[0]
    app.multiselect[0].set_value([region]).run()
    assert not app.exception
    expected = analytics_customers().query("region == @region")
    assert app.metric[0].value == f"{len(expected):,}"
    assert len(app.dataframe[-1].value) == len(expected)
    app.multiselect[0].set_value([]).run()
    assert not app.exception
    assert app.metric[0].value == "0"
    assert app.metric[2].value == "N/A"
    assert len(app.get("plotly_chart")) == 0
    assert any("No matching customers" in item.value for item in app.markdown)


def test_analytics_database_error():
    with patch("ui.customer_analytics.analytics_customers", side_effect=OperationalError("", {}, Exception("private"))):
        app = AppTest.from_string(SCRIPT).run()
    assert not app.exception
    assert any("Customer data unavailable" in item.value for item in app.markdown)
    assert not app.metric


def test_analytics_empty_database():
    with patch("ui.customer_analytics.analytics_customers", return_value=pd.DataFrame()):
        app = AppTest.from_string(SCRIPT).run()
    assert not app.exception
    assert any("No customer data" in item.value for item in app.markdown)
