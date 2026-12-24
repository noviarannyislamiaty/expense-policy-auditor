"""Input normalisation for expense lines and leave records."""
from __future__ import annotations

import pandas as pd

REQUIRED_COLUMNS = ["line_id", "report_id", "employee_id", "date", "category", "merchant", "amount"]
DEFAULTS = {
    "city": "", "receipt_attached": 0, "miles": 0.0, "nights": 0, "attendees": 0,
    "client_attendees": 0, "approval_level": "none", "justification": "", "description": "",
}


class SchemaError(ValueError):
    pass


def normalize_expenses(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise SchemaError(f"expense data is missing columns: {missing}")
    out = df.copy()
    for col, default in DEFAULTS.items():
        if col not in out.columns:
            out[col] = default
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    if out["date"].isna().any():
        bad = out.loc[out["date"].isna(), "line_id"].tolist()[:5]
        raise SchemaError(f"unparseable dates on lines {bad}")
    out["amount"] = pd.to_numeric(out["amount"], errors="coerce")
    if out["amount"].isna().any() or (out["amount"] < 0).any():
        raise SchemaError("amount must be a non-negative number on every line")
    for col in ("miles",):
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0)
    for col in ("nights", "attendees", "client_attendees", "receipt_attached"):
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0).astype(int)
    for col in ("category", "merchant", "city", "approval_level", "justification", "description",
                "line_id", "report_id", "employee_id"):
        out[col] = out[col].fillna("").astype(str)
    out["category"] = out["category"].str.strip().str.lower()
    out["approval_level"] = out["approval_level"].str.strip().str.lower()
    if out["line_id"].duplicated().any():
        raise SchemaError("line_id must be unique")
    return out.reset_index(drop=True)


def normalize_leave(df: pd.DataFrame | None) -> pd.DataFrame:
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=["employee_id", "start_date", "end_date"])
    out = df.copy()
    out["start_date"] = pd.to_datetime(out["start_date"])
    out["end_date"] = pd.to_datetime(out["end_date"])
    if (out["end_date"] < out["start_date"]).any():
        raise SchemaError("leave end_date before start_date")
    out["employee_id"] = out["employee_id"].astype(str)
    return out
