"""Shared strict CSV parsing and spreadsheet-safe exports."""
import csv
import io
from pathlib import Path
import pandas as pd
from utils.validators import InputValidationError


def read_customer_csv(source):
    try:
        if isinstance(source, bytes):
            content = source
        elif isinstance(source, (str, Path)):
            content = Path(source).read_bytes()
        else:
            content = source.read()
        if isinstance(content, bytes):
            content = content.decode("utf-8-sig")
        header = next(csv.reader(io.StringIO(content)))
        if len(header) != len(set(header)):
            raise InputValidationError(["Duplicate CSV column names are not allowed."])
        return pd.read_csv(io.StringIO(content), dtype={"customer_id": str})
    except InputValidationError:
        raise
    except (OSError, ValueError, UnicodeError, StopIteration, AttributeError, TypeError, csv.Error) as exc:
        raise InputValidationError(["Provide a nonempty UTF-8 CSV file."]) from exc


def export_csv(records):
    """Escape formula-like text in downloaded copies; never mutate source data."""
    safe = records.copy()
    def escape(value):
        if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
            return "'" + value
        return value
    for column in safe.select_dtypes(include=["object", "string"]).columns:
        safe[column] = safe[column].map(escape)
    safe.columns = [escape(name) for name in safe.columns]
    return safe.to_csv(index=False).encode("utf-8")
