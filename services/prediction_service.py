"""Individual and vectorized batch inference; persistence is opt-in."""
import hashlib
import json
from pathlib import Path
from collections.abc import Mapping
from datetime import datetime, timezone

import pandas as pd

from services.model_service import ModelService, ROOT
from utils.validators import FeatureValidator, InputValidationError, validate_customer_id

ACTIONS = {
    "High Risk": "Review customer needs and consider personalized retention outreach",
    "Medium Risk": "Offer targeted engagement and monitor activity",
    "Low Risk": "Maintain regular engagement and monitor activity",
}


class PredictionService:
    def __init__(self, model_service=None, repository=None, root=ROOT):
        self.root = Path(root)
        self.model_service = model_service or ModelService(self.root)
        self.validator = FeatureValidator(self.root / "data/cleaned_fintech_customers.csv", self.model_service.features)
        self.repository = repository
        self.model_version = "sha256:" + hashlib.sha256((self.root / "models/best_model.joblib").read_bytes()).hexdigest()

    def _repository(self):
        if self.repository is None:
            from database.connection import get_engine
            from database.repository import PredictionRepository
            self.repository = PredictionRepository(get_engine())
        return self.repository

    def close(self):
        """Dispose the repository engine when the service is no longer needed."""
        if self.repository is not None and hasattr(self.repository, "close"):
            self.repository.close()

    def predict_customer(self, customer_id, *, save=False):
        customer_id = validate_customer_id(customer_id)
        record = self._repository().get_customer(customer_id)
        if record is None:
            raise InputValidationError([f"Customer {customer_id} was not found."])
        return self._predict(pd.DataFrame([record]), "live", save)

    def predict_manual(self, features, *, customer_id=None, save=False):
        if not isinstance(features, Mapping):
            raise InputValidationError(["Manual features must be a mapping of feature names to values."])
        record = dict(features)
        if customer_id is not None:
            if "customer_id" in record and record["customer_id"] != customer_id:
                raise InputValidationError(["Conflicting customer IDs."])
            record["customer_id"] = customer_id
        return self._predict(pd.DataFrame([record]), "live", save)

    def predict_batch(self, records, *, save=False):
        return self._predict(records, "batch", save)

    def predict_csv(self, uploaded_csv, *, save=False):
        """Accept a pathlib path or an uploaded binary/text file object."""
        from utils.csv_io import read_customer_csv
        records = read_customer_csv(uploaded_csv)
        return self.predict_batch(records, save=save)

    def _predict(self, records, source, save):
        if not isinstance(save, bool):
            raise InputValidationError(["save must be True or False."])
        data = self.validator.validate(records)
        if save and "customer_id" not in data:
            raise InputValidationError(["Saving requires a customer_id for every row."])
        result = self.model_service.predict(data.loc[:, self.model_service.features])
        result["recommended_action"] = result.risk_category.map(ACTIONS)
        result.insert(0, "row_number", range(1, len(result) + 1))
        if "customer_id" in data:
            result.insert(1, "customer_id", data.customer_id.to_numpy())
        result["model_version"] = self.model_version
        result["prediction_source"] = source
        result["prediction_timestamp"] = datetime.now(timezone.utc).replace(tzinfo=None)
        result["saved"] = False
        if save:
            # Same customer, model, source, thresholds and inputs form one idempotent write.
            config = self.model_service.config
            rows = result.drop(columns=["row_number", "saved"]).to_dict("records")
            features = data[self.model_service.features].to_dict("records")
            for row, inputs in zip(rows, features):
                normalized = {key: value if key in self.validator.categories else float(value)
                              for key, value in inputs.items()}
                fingerprint = json.dumps({"features": normalized, "config": config}, sort_keys=True, allow_nan=False)
                row["source_record_key"] = hashlib.sha256(fingerprint.encode()).hexdigest()
                row["imported_at"] = row["prediction_timestamp"]
                row["actual_churn"] = None
                for key in ["classification_threshold", "medium_risk_threshold", "high_risk_threshold"]:
                    row[key] = config[key]
            persisted = self._repository().save_predictions(rows)
            result["prediction_id"] = [row["prediction_id"] for row in persisted]
            result["prediction_timestamp"] = [row["prediction_timestamp"] for row in persisted]
            result["saved"] = True
        return result
