"""Read-only verification of the exported churn model and historical predictions."""
import json
from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


class ModelVerificationError(ValueError):
    """An artifact or prediction failed verification."""


def read_csv(path):
    try:
        return pd.read_csv(Path(path))
    except (OSError, ValueError) as exc:
        raise ModelVerificationError(f"Cannot read CSV {path}: {exc}") from exc


class ModelService:
    def __init__(self, root=ROOT):
        self.root = Path(root)
        try:
            self.config = json.loads((self.root / "models/model_config.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ModelVerificationError(f"Cannot read model configuration: {exc}") from exc
        if not isinstance(self.config, dict):
            raise ModelVerificationError("Configuration must be a JSON object.")
        self.features = self.config.get("selected_features")
        if (not isinstance(self.features, list) or len(self.features) != 14
                or not all(isinstance(name, str) for name in self.features)
                or len(set(self.features)) != 14
                or set(self.features) & {"customer_id", "churn_90d", "risk_segment"}):
            raise ModelVerificationError("Expected 14 unique, permitted feature names.")
        for key in ("classification_threshold", "medium_risk_threshold", "high_risk_threshold"):
            value = self.config.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
                raise ModelVerificationError(f"Invalid threshold: {key}")
        if self.config["medium_risk_threshold"] >= self.config["high_risk_threshold"]:
            raise ModelVerificationError("Medium-risk threshold must be below high-risk threshold.")
        try:
            with warnings.catch_warnings(record=True) as captured:
                warnings.simplefilter("always")
                self.model = joblib.load(self.root / "models/best_model.joblib")
            self.compatibility_warnings = [str(item.message) for item in captured]
        except Exception as exc:
            raise ModelVerificationError(f"Cannot load model: {exc}") from exc
        if not callable(getattr(self.model, "predict_proba", None)):
            raise ModelVerificationError("Model does not support predict_proba().")
        if list(getattr(self.model, "feature_names_in_", [])) != self.features:
            raise ModelVerificationError("Model feature names/order differ from configuration.")
        classes = list(getattr(self.model, "classes_", []))
        if len(classes) != 2 or set(classes) != {0, 1}:
            raise ModelVerificationError("Expected binary classes 0 and 1.")
        self.churn_index = classes.index(1)

    def predict(self, records):
        if records.empty or records.columns.duplicated().any():
            raise ModelVerificationError("Customer records must be nonempty with unique columns.")
        missing = set(self.features) - set(records.columns)
        if missing:
            raise ModelVerificationError(f"Missing features: {sorted(missing)}")
        # The saved model performs all encoding, imputation and scaling.
        features = records.loc[:, self.features]
        try:
            probabilities = np.asarray(self.model.predict_proba(features), dtype=float)
        except Exception as exc:
            raise ModelVerificationError(f"Probability generation failed: {exc}") from exc
        if (probabilities.shape != (len(records), 2)
                or not np.isfinite(probabilities).all()
                or ((probabilities < 0) | (probabilities > 1)).any()
                or not np.allclose(probabilities.sum(axis=1), 1)):
            raise ModelVerificationError("Invalid probability matrix: expected finite normalized values in [0, 1].")
        churn = probabilities[:, self.churn_index]
        return pd.DataFrame({
            "churn_probability": churn,
            "predicted_churn": (churn >= self.config["classification_threshold"]).astype(int),
            "risk_category": np.select(
                [churn >= self.config["high_risk_threshold"], churn >= self.config["medium_risk_threshold"]],
                ["High Risk", "Medium Risk"], default="Low Risk"),
        }, index=records.index)

    def compare_historical(self, customers, historical, atol=1e-8, rtol=1e-6):
        if not np.isfinite([atol, rtol]).all() or min(atol, rtol) < 0:
            raise ModelVerificationError("Comparison tolerances must be finite and nonnegative.")
        for label, frame in [("cleaned dataset", customers), ("historical report", historical)]:
            if frame.empty or "customer_id" not in frame:
                raise ModelVerificationError(f"Missing customer IDs in {label}.")
            if frame.customer_id.isna().any() or frame.customer_id.duplicated().any():
                raise ModelVerificationError(f"Null or duplicate customer IDs in {label}.")
        if "churn_probability" not in historical:
            raise ModelVerificationError("Historical report lacks churn_probability.")
        missing = historical.loc[~historical.customer_id.isin(customers.customer_id), "customer_id"]
        if len(missing):
            raise ModelVerificationError(f"{len(missing)} historical IDs absent from dataset: {missing.head().tolist()}")
        aligned = customers.set_index("customer_id").loc[historical.customer_id]
        current = self.predict(aligned).reset_index(drop=True)
        try:
            saved = historical.churn_probability.to_numpy(dtype=float)
        except (ValueError, TypeError) as exc:
            raise ModelVerificationError("Historical probabilities must be numeric.") from exc
        if not np.isfinite(saved).all() or ((saved < 0) | (saved > 1)).any():
            raise ModelVerificationError("Historical probabilities must be finite and in [0, 1].")
        comparison = pd.DataFrame({"customer_id": historical.customer_id.to_numpy(),
                                   "historical_probability": saved,
                                   "new_probability": current.churn_probability.to_numpy()})
        comparison["absolute_difference"] = abs(comparison.new_probability - saved)
        comparison["matches"] = np.isclose(comparison.new_probability, saved, atol=atol, rtol=rtol)
        return comparison



def load_raw_test_records(root=ROOT):
    """Restore original raw test inputs with IDs; retain missing values for the pipeline."""
    try:
        prepared = joblib.load(Path(root) / "artifacts/prepared_data.joblib")
        raw = prepared["X_test_raw"]
        ids = prepared["test_customer_ids"]
        labels = prepared["y_test"]
        if not isinstance(raw, pd.DataFrame) or not isinstance(ids, pd.Series) or not isinstance(labels, pd.Series):
            raise ValueError("Expected a DataFrame and indexed ID/label Series.")
        if not raw.index.is_unique or not ids.index.is_unique or not labels.index.is_unique:
            raise ValueError("Raw test indexes must be unique.")
        if set(raw.index) != set(ids.index) or set(raw.index) != set(labels.index):
            raise ValueError("Raw inputs, IDs and labels must have matching indexes.")
        records = raw.copy()
        records["customer_id"] = ids.reindex(raw.index).to_numpy()
        records["churn_90d"] = labels.reindex(raw.index).to_numpy()
        if records.customer_id.isna().any() or records.customer_id.duplicated().any():
            raise ValueError("Raw test customer IDs must be present and unique.")
        if not records.churn_90d.isin([0, 1]).all():
            raise ValueError("Raw test labels must be binary.")
        return records
    except Exception as exc:
        raise ModelVerificationError(f"Cannot load original raw test inputs: {exc}") from exc


def verify_original_test(service, historical):
    """Compare raw-test inference and labels to the historical report, aligned by ID."""
    required = {"customer_id", "actual_churn", "predicted_churn", "churn_probability", "risk_category"}
    if historical.empty or not required.issubset(historical.columns):
        raise ModelVerificationError("Historical report is empty or missing required columns.")
    raw = load_raw_test_records(service.root)
    if set(raw.customer_id) != set(historical.customer_id):
        raise ModelVerificationError("Historical and prepared test customer ID sets differ.")
    comparison = service.compare_historical(raw, historical)
    aligned = raw.set_index("customer_id").loc[historical.customer_id]
    result = service.predict(aligned)
    comparison["class_matches"] = result.predicted_churn.to_numpy() == historical.predicted_churn.to_numpy()
    comparison["risk_matches"] = result.risk_category.to_numpy() == historical.risk_category.to_numpy()
    comparison["label_matches"] = aligned.churn_90d.to_numpy() == historical.actual_churn.to_numpy()
    return comparison
