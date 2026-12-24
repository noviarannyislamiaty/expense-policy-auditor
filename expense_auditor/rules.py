"""Deterministic policy rules evaluated on every expense line (and per employee-day for meals)."""
from __future__ import annotations

import pandas as pd

from .policy import Policy

FLAG_COLUMNS = ["line_id", "report_id", "employee_id", "violation_type", "severity", "detail", "key"]


def _flag(row, vtype: str, policy: Policy, detail: str, key: str | None = None) -> dict:
    return dict(line_id=row.line_id, report_id=row.report_id, employee_id=row.employee_id,
                violation_type=vtype, severity=policy.severity(vtype), detail=detail,
                key=key if key is not None else row.line_id)


def line_rules(df: pd.DataFrame, policy: Policy) -> list[dict]:
    flags: list[dict] = []
    receipt_limit = float(policy.get("receipt_required_above"))
    exempt = set(policy.get("receipt_exempt_categories", []))
    rate = float(policy.get("mileage_rate_per_mile"))
    tol = float(policy.get("mileage_tolerance", 0.01))
    ent = policy.get("entertainment", {})
    alcohol = policy.get("alcohol", {})
    weekend_ok = policy.get("weekend", {}).get("allowed_with_justification", True)
    for row in df.itertuples(index=False):
        cat = row.category
        if row.nights > 0 and cat == "hotel":
            nightly = row.amount / row.nights
            cap = policy.hotel_cap(row.city)
            if nightly > cap + 0.005:
                flags.append(_flag(row, "hotel_over_cap", policy,
                                   f"nightly rate {nightly:.2f} > cap {cap:.2f} ({policy.tier_for_city(row.city)})"))
        if row.amount > receipt_limit and cat not in exempt and not row.receipt_attached:
            flags.append(_flag(row, "missing_receipt", policy, f"{row.amount:.2f} > {receipt_limit:.2f} without receipt"))
        if cat == "alcohol" and alcohol.get("requires_client_attendee", True) and row.client_attendees < 1:
            flags.append(_flag(row, "alcohol_not_allowed", policy, "alcohol without a client attendee"))
        if cat == "entertainment":
            if ent.get("requires_attendees", True) and row.attendees < 1:
                flags.append(_flag(row, "entertainment_no_attendees", policy, "no attendees listed"))
            elif row.attendees >= 1 and row.amount / row.attendees > float(ent.get("max_per_attendee", 1e12)) + 0.005:
                flags.append(_flag(row, "entertainment_over_cap", policy,
                                   f"{row.amount / row.attendees:.2f} per attendee > {ent['max_per_attendee']:.2f}"))
        if row.date.weekday() >= 5 and (not weekend_ok or not row.justification.strip()):
            flags.append(_flag(row, "weekend_unjustified", policy, f"{row.date:%A} without justification"))
        if cat == "mileage":
            allowed = row.miles * rate
            if row.amount > allowed + tol:
                flags.append(_flag(row, "mileage_overclaim", policy,
                                   f"claimed {row.amount:.2f} > {row.miles:.0f} mi x {rate} = {allowed:.2f}"))
        required = policy.required_approval(row.amount)
        if policy.approval_rank(row.approval_level) < policy.approval_rank(required):
            flags.append(_flag(row, "approval_insufficient", policy,
                               f"needs {required}, has '{row.approval_level or 'none'}'"))
    return flags


def per_diem_rule(df: pd.DataFrame, policy: Policy) -> list[dict]:
    meals = df[df["category"] == "meals"]
    flags = []
    if meals.empty:
        return flags
    for (emp, day), g in meals.groupby(["employee_id", meals["date"].dt.date]):
        limit = max(policy.per_diem(c) for c in g["city"])  # most generous city that day
        total = float(g["amount"].sum())
        if total > limit + 0.005:
            row = g.loc[g["amount"].idxmax()]
            flags.append(dict(line_id=row.line_id, report_id=row.report_id, employee_id=emp,
                              violation_type="meal_over_per_diem", severity=policy.severity("meal_over_per_diem"),
                              detail=f"meals {total:.2f} on {day} > per diem {limit:.2f}",
                              key=f"{emp}|{day.isoformat()}"))
    return flags


def leave_rule(df: pd.DataFrame, leave: pd.DataFrame, policy: Policy) -> list[dict]:
    flags = []
    if leave is None or leave.empty:
        return flags
    by_emp = {e: list(zip(g["start_date"], g["end_date"])) for e, g in leave.groupby("employee_id")}
    for row in df.itertuples(index=False):
        for s, e in by_emp.get(row.employee_id, []):
            if s <= row.date <= e:
                flags.append(_flag(row, "on_leave", policy, f"dated {row.date:%Y-%m-%d} during leave {s:%Y-%m-%d}..{e:%Y-%m-%d}"))
                break
    return flags
