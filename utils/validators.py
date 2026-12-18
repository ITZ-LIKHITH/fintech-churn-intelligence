"""Validate raw model inputs without encoding or scaling them."""
import re

import numpy as np
import pandas as pd


class InputValidationError(ValueError):
    """Contains row-level errors; no rows are predicted or saved on failure."""

    def __init__(self, errors):
        self.errors = errors
        super().__init__("; ".join(errors))


def validate_customer_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", value):
        raise InputValidationError(["customer_id must be 1-32 letters, digits, underscores or hyphens."])
    return value


class FeatureValidator:
    def __init__(self, dataset_path, features):
        self.features = list(features)
        reference = pd.read_csv(dataset_path, usecols=self.features)
        self.categories = {name: sorted(reference[name].dropna().unique().tolist())
                           for name in self.features if reference[name].dtype == object}
        self.integer_features = [name for name in self.features
                                 if pd.api.types.is_integer_dtype(reference[name])]
        self.binary_features = [name for name in self.integer_features
                                if set(reference[name].unique()) == {0, 1}]

    def validate(self, records):
        if not isinstance(records, pd.DataFrame) or records.empty:
            raise InputValidationError(["Provide at least one customer record."])
        if records.columns.duplicated().any():
            raise InputValidationError(["Duplicate column names are not allowed."])
        missing = set(self.features) - set(records.columns)
        if missing:
            raise InputValidationError([f"Missing required features: {sorted(missing)}"])
        data = records.reset_index(drop=True).copy()
        errors = []

        def reject(mask, column, message):
            for position in np.flatnonzero(np.asarray(mask)):
                errors.append(f"Row {position + 1}, {column}: {message}")

        if "customer_id" in data:
            ids = data.customer_id
            valid = ids.map(lambda value: isinstance(value, str) and bool(re.fullmatch(r"[A-Za-z0-9_-]{1,32}", value)))
            reject(~valid, "customer_id", "invalid or missing ID")
            reject(ids.duplicated(keep=False), "customer_id", "duplicate ID in this batch")
        for name in self.features:
            values = data[name]
            if name in self.categories:
                reject(~values.isin(self.categories[name]), name, f"expected one of {self.categories[name]}")
                continue
            numeric = pd.to_numeric(values, errors="coerce")
            invalid = numeric.isna() | ~np.isfinite(numeric) | (numeric < 0)
            reject(invalid, name, "expected a finite nonnegative number")
            if name in self.integer_features:
                reject(~invalid & (numeric % 1 != 0), name, "expected a whole number")
            if name in self.binary_features:
                reject(~numeric.isin([0, 1]), name, "expected 0 or 1")
            if name == "age":
                reject(numeric > 125, name, "must not exceed 125")
            data[name] = numeric
        if errors:
            raise InputValidationError(errors)
        return data



def partition_valid_rows(records, validator):
    """Validate once, retaining original row positions for partial batch previews."""
    try:
        validator.validate(records)
        return records.reset_index(drop=True).copy(), pd.DataFrame(columns=["row_number", "error"]), list(range(1, len(records)+1))
    except InputValidationError as exc:
        errors = []
        for message in exc.errors:
            match = re.match(r"Row (\d+), (.*)", message)
            if not match:
                raise  # Missing columns or malformed schema invalidate the entire upload.
            errors.append({"row_number": int(match.group(1)), "error": match.group(2)})
        rejected = {item["row_number"] for item in errors}
        positions = [number for number in range(1, len(records)+1) if number not in rejected]
        return records.iloc[[number-1 for number in positions]].reset_index(drop=True).copy(), pd.DataFrame(errors), positions
