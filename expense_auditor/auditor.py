"""Orchestrates rules + detectors and produces flags, report risk scores and employee findings."""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from . import detectors, rules
from .policy import Policy, load_policy
from .schema import normalize_expenses, normalize_leave

FLAG_COLUMNS = rules.FLAG_COLUMNS


@dataclass
class AuditResult:
    expenses: pd.DataFrame
    flags: pd.DataFrame
    reports: pd.DataFrame
    employee_benford: pd.DataFrame
    benford_global: dict
    policy: Policy = field(repr=False)

    def flagged_line_ids(self) -> set[str]:
        return set(self.flags["line_id"]) - {""}

    def summary(self) -> dict:
        by_type = self.flags["violation_type"].value_counts().to_dict()
        bands = self.reports["risk_band"].value_counts().to_dict()
        return dict(
            lines=int(len(self.expenses)),
            reports=int(len(self.reports)),
            employees=int(self.expenses["employee_id"].nunique()),
            total_amount=round(float(self.expenses["amount"].sum()), 2),
            flags=int(len(self.flags)),
            flagged_lines=len(self.flagged_line_ids()),
            flagged_amount=round(float(self.expenses.loc[self.expenses["line_id"].isin(self.flagged_line_ids()),
                                                         "amount"].sum()), 2),
            violations_by_type={k: int(v) for k, v in by_type.items()},
            risk_bands={k: int(v) for k, v in bands.items()},
            benford_flagged_employees=self.employee_benford.loc[self.employee_benford["flagged"], "employee_id"].tolist(),
            benford_global_mad=round(self.benford_global["mad"], 4),
            benford_global_conformity=self.benford_global["conformity"],
        )


def score_reports(expenses: pd.DataFrame, flags: pd.DataFrame, emp_benford: pd.DataFrame,
                  policy: Policy) -> pd.DataFrame:
    bands = policy.get("risk_bands", {"low": 0, "medium": 25, "high": 50})
    benford_emps = set(emp_benford.loc[emp_benford["flagged"], "employee_id"]) if len(emp_benford) else set()
    base = expenses.groupby("report_id").agg(employee_id=("employee_id", "first"), lines=("line_id", "count"),
                                             total_amount=("amount", "sum"), first_date=("date", "min"),
                                             last_date=("date", "max")).reset_index()
    rows = []
    fl_by_report = {r: g for r, g in flags.groupby("report_id")} if len(flags) else {}
    for rec in base.to_dict("records"):
        g = fl_by_report.get(rec["report_id"])
        score, reasons = 0, []
        if g is not None:
            for vtype, gg in g.groupby("violation_type"):
                sev = int(gg["severity"].iloc[0])
                # diminishing returns: first hit full severity, later hits half each
                score += sev + (len(gg) - 1) * sev // 2
                reasons.append(f"{vtype} x{len(gg)}: {gg['detail'].iloc[0]}")
        if rec["employee_id"] in benford_emps:
            score += policy.severity("benford_anomaly")
            reasons.append("benford_anomaly: employee's first-digit pattern deviates from org baseline")
        score = min(100, score)
        band = "high" if score >= bands["high"] else "medium" if score >= bands["medium"] else "low"
        rows.append(dict(**rec, n_flags=0 if g is None else len(g), risk_score=score, risk_band=band,
                         reasons="; ".join(reasons)))
    out = pd.DataFrame(rows)
    out["total_amount"] = out["total_amount"].round(2)
    return out.sort_values(["risk_score", "total_amount"], ascending=[False, False]).reset_index(drop=True)


def run_audit(expenses: pd.DataFrame, leave: pd.DataFrame | None = None, policy: Policy | None = None) -> AuditResult:
    policy = policy or load_policy()
    df = normalize_expenses(expenses)
    lv = normalize_leave(leave)
    flags = []
    flags += rules.line_rules(df, policy)
    flags += rules.per_diem_rule(df, policy)
    flags += rules.leave_rule(df, lv, policy)
    dups = detectors.detect_duplicates(df, policy)
    flags += dups
    flags += detectors.detect_splits(df, policy, exclude_lines={f["line_id"] for f in dups})
    flags += detectors.detect_round_amounts(df, policy)
    flag_df = pd.DataFrame(flags, columns=FLAG_COLUMNS)
    emp_b = detectors.benford_by_employee(df, policy)
    glob = detectors.benford_global(df)
    reports = score_reports(df, flag_df, emp_b, policy)
    return AuditResult(df, flag_df, reports, emp_b, glob, policy)
