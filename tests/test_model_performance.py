import shutil
import pandas as pd
import pytest
from unittest.mock import patch
from streamlit.testing.v1 import AppTest
from database.connection import ROOT
from services.evaluation_service import load_evaluation, tuning_pairs


def test_saved_evaluation_audit():
    data = load_evaluation()
    assert data["issues"] == []
    assert data["confusion"].tolist() == [[18251,749],[763,237]]
    assert data["prevalence"] == 0.05
    assert data["computed"]["PR-AUC (AP)"] == pytest.approx(0.17809564661328875)
    assert data["best_threshold"].Threshold == pytest.approx(0.13)
    pairs = tuning_pairs(data["tuning"])
    assert len(pairs) == 4
    assert set(pairs.Model) == {"Logistic Regression", "XGBoost"}


def test_modified_report_is_flagged(tmp_path):
    for folder in ["models", "outputs"]:
        (tmp_path / folder).mkdir()
    shutil.copyfile(ROOT / "models/model_config.json", tmp_path / "models/model_config.json")
    for name in ["final_model_performance.csv", "model_comparison.csv", "tuned_model_comparison.csv", "threshold_analysis.csv", "feature_importance.csv", "customer_risk_report.csv"]:
        shutil.copyfile(ROOT / "outputs" / name, tmp_path / "outputs" / name)
    path = tmp_path / "outputs/final_model_performance.csv"
    report = pd.read_csv(path)
    report.loc[0,"Recall"] = 0.8
    report.to_csv(path,index=False)
    assert any("Recall" in issue for issue in load_evaluation(tmp_path)["issues"])


def test_performance_page():
    app = AppTest.from_string("from ui.model_performance import render; render()", default_timeout=30).run()
    assert not app.exception
    assert len(app.get("plotly_chart")) == 5
    assert app.metric[0].value == "92.44%"
    assert app.metric[2].value == "23.70%"
    assert not app.slider and not app.number_input and not app.button
    text = " ".join(item.value for item in app.markdown)
    assert "95.00%" in text and "5.00%" in text
    assert "Saved evaluation checks passed" in text
    app.selectbox[0].set_value("Recall").run()
    assert not app.exception


def test_performance_missing_file():
    with patch("ui.model_performance.load_evaluation", side_effect=FileNotFoundError("Missing evaluation file")):
        app = AppTest.from_string("from ui.model_performance import render; render()").run()
    assert not app.exception
    assert any("Evaluation unavailable" in item.value for item in app.markdown)
