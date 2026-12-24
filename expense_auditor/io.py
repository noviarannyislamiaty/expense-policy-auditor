"""File helpers with paths relative to the project root."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .policy import PROJECT_ROOT

DATA_DIR = PROJECT_ROOT / "data"


def read_expenses(path: str | Path | None = None) -> pd.DataFrame:
    return pd.read_csv(path or DATA_DIR / "expenses.csv", keep_default_na=False,
                       dtype={"justification": str, "description": str, "approval_level": str})


def read_leave(path: str | Path | None = None) -> pd.DataFrame:
    p = Path(path or DATA_DIR / "leave.csv")
    return pd.read_csv(p) if p.exists() else pd.DataFrame(columns=["employee_id", "start_date", "end_date"])


def read_truth(path: str | Path | None = None) -> pd.DataFrame:
    return pd.read_csv(path or DATA_DIR / "ground_truth.csv", dtype=str)
