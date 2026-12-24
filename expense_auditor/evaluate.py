"""Measure detection precision / recall against the generator's ground truth."""
from __future__ import annotations

import pandas as pd

from .auditor import AuditResult

KEYED_TYPES = {"meal_over_per_diem", "duplicate_claim"}  # evaluated on 'key'


def _truth_keys(truth: pd.DataFrame, vtype: str) -> set[str]:
    t = truth[truth["violation_type"] == vtype]
    if vtype in KEYED_TYPES or vtype == "benford_anomaly":
        return set(t["key"].astype(str))
    keys: set[str] = set()
    for lids in t["line_ids"].astype(str):
        keys.update(x for x in lids.split(";") if x)
    return keys


def _pred_keys(result: AuditResult, vtype: str) -> set[str]:
    if vtype == "benford_anomaly":
        eb = result.employee_benford
        return set(eb.loc[eb["flagged"], "employee_id"])
    f = result.flags[result.flags["violation_type"] == vtype]
    return set(f["key"].astype(str)) if vtype in KEYED_TYPES else set(f["line_id"])


def evaluate(result: AuditResult, truth: pd.DataFrame) -> pd.DataFrame:
    types = sorted(set(truth["violation_type"]) | set(result.flags["violation_type"]))
    rows = []
    for vt in types:
        t, p = _truth_keys(truth, vt), _pred_keys(result, vt)
        tp, fp, fn = len(t & p), len(p - t), len(t - p)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        rows.append(dict(violation_type=vt, truth=len(t), predicted=len(p), tp=tp, fp=fp, fn=fn,
                         precision=round(prec, 3), recall=round(rec, 3), f1=round(f1, 3)))
    df = pd.DataFrame(rows)
    tp, fp, fn = df["tp"].sum(), df["fp"].sum(), df["fn"].sum()
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    micro = dict(violation_type="ALL (micro)", truth=int(df["truth"].sum()), predicted=int(df["predicted"].sum()),
                 tp=int(tp), fp=int(fp), fn=int(fn), precision=round(prec, 3), recall=round(rec, 3),
                 f1=round(2 * prec * rec / (prec + rec), 3) if prec + rec else 0.0)
    return pd.concat([df, pd.DataFrame([micro])], ignore_index=True)
