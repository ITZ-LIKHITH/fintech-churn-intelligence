"""Diagnose exported-input differences without changing artifacts or tolerance."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json
import numpy as np
import pandas as pd
from services.model_service import ModelService, ROOT, load_raw_test_records


def audit():
    model = ModelService()
    historical = pd.read_csv(ROOT / "outputs/customer_risk_report.csv").set_index("customer_id")
    raw = load_raw_test_records().set_index("customer_id").loc[historical.index, model.features]
    cleaned = pd.read_csv(ROOT / "data/cleaned_fintech_customers.csv").set_index("customer_id").loc[historical.index, model.features]
    raw_result, clean_result = model.predict(raw), model.predict(cleaned)
    comparison = {}
    for label, result in [("prepared_raw", raw_result), ("cleaned_csv", clean_result)]:
        delta = abs(result.churn_probability.to_numpy() - historical.churn_probability.to_numpy())
        comparison[label] = {"probability_mismatches": int((~np.isclose(result.churn_probability, historical.churn_probability, atol=1e-8, rtol=1e-6)).sum()),
                             "max_absolute_difference": float(delta.max()),
                             "classification_mismatches": int((result.predicted_churn.to_numpy() != historical.predicted_churn.to_numpy()).sum()),
                             "risk_mismatches": int((result.risk_category.to_numpy() != historical.risk_category.to_numpy()).sum())}
    comparison["feature_differences"] = {column: {"raw_missing": int(raw[column].isna().sum()),
         "nonmissing_differences": int((raw[column].ne(cleaned[column]) & raw[column].notna()).sum())}
         for column in model.features if raw[column].ne(cleaned[column]).any()}
    return comparison


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
