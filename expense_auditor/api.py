"""FastAPI service: run with `uvicorn expense_auditor.api:app` (uvicorn not required for tests)."""
from __future__ import annotations

from typing import Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import __version__
from .auditor import run_audit
from .policy import load_policy
from .qa import PolicyQA
from .schema import SchemaError

app = FastAPI(title="Expense Report Policy Auditor", version=__version__)
_POLICY = load_policy()
_QA = PolicyQA()


class ExpenseLine(BaseModel):
    line_id: str
    report_id: str
    employee_id: str
    date: str
    category: str
    merchant: str
    amount: float = Field(ge=0)
    city: str = ""
    receipt_attached: int = 0
    miles: float = 0.0
    nights: int = 0
    attendees: int = 0
    client_attendees: int = 0
    approval_level: str = "none"
    justification: str = ""
    description: str = ""


class LeavePeriod(BaseModel):
    employee_id: str
    start_date: str
    end_date: str


class AuditRequest(BaseModel):
    lines: list[ExpenseLine] = Field(min_length=1)
    leave: Optional[list[LeavePeriod]] = None


class Question(BaseModel):
    question: str = Field(min_length=1)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__, "policy_version": _POLICY.get("version")}


@app.post("/audit")
def audit(req: AuditRequest) -> dict:
    df = pd.DataFrame([ln.model_dump() for ln in req.lines])
    leave = pd.DataFrame([lv.model_dump() for lv in req.leave]) if req.leave else None
    try:
        res = run_audit(df, leave, _POLICY)
    except SchemaError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    reports = res.reports.copy()
    for c in ("first_date", "last_date"):
        reports[c] = reports[c].dt.strftime("%Y-%m-%d")
    return {"summary": res.summary(), "flags": res.flags.to_dict("records"), "reports": reports.to_dict("records")}


@app.post("/ask")
def ask(q: Question) -> dict:
    return _QA.answer(q.question)
