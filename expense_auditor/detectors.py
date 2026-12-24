"""Anomaly detectors: duplicates, split transactions, round numbers and first-digit (Benford) tests."""
from __future__ import annotations

import math
import re
from difflib import SequenceMatcher

import numpy as np
import pandas as pd
from scipy import stats

from .policy import Policy

_STOP = {"inc", "llc", "ltd", "co", "corp", "the"}
_ABBR = {"htl": "hotel", "supply": "supplies", "intl": "international", "svc": "service"}
BENFORD = np.array([math.log10(1 + 1 / d) for d in range(1, 10)])


def normalize_merchant(name: str) -> str:
    s = str(name).lower().replace("&", " and ")
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    tokens = [_ABBR.get(t, t) for t in s.split() if t not in _STOP and not t.isdigit()]
    return " ".join(tokens)


def merchant_similarity(a: str, b: str) -> float:
    na, nb = normalize_merchant(a), normalize_merchant(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    return SequenceMatcher(None, na, nb).ratio()


def _flag(row, vtype, policy: Policy, detail, key) -> dict:
    return dict(line_id=row["line_id"], report_id=row["report_id"], employee_id=row["employee_id"],
                violation_type=vtype, severity=policy.severity(vtype), detail=detail, key=key)


# ----------------------------------------------------------------- duplicates
def detect_duplicates(df: pd.DataFrame, policy: Policy) -> list[dict]:
    """Same employee, same date, same amount and a fuzzy-matching merchant name."""
    thr = float(policy.get("duplicate_detection", {}).get("merchant_similarity", 0.8))
    flags = []
    work = df.assign(_cents=(df["amount"] * 100).round().astype(int), _day=df["date"].dt.date)
    for _, g in work.groupby(["employee_id", "_day", "_cents"]):
        if len(g) < 2:
            continue
        rows = g.sort_values("line_id").to_dict("records")
        flagged = set()
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                if rows[j]["line_id"] in flagged:
                    continue
                sim = merchant_similarity(rows[i]["merchant"], rows[j]["merchant"])
                if sim >= thr:
                    pair = "|".join(sorted([rows[i]["line_id"], rows[j]["line_id"]]))
                    flags.append(_flag(rows[j], "duplicate_claim", policy,
                                       f"duplicate of {rows[i]['line_id']} ('{rows[i]['merchant']}' ~ "
                                       f"'{rows[j]['merchant']}', similarity {sim:.2f})", pair))
                    flagged.add(rows[j]["line_id"])
    return flags


# ------------------------------------------------------------------- splits
def detect_splits(df: pd.DataFrame, policy: Policy, exclude_lines: set[str] | None = None) -> list[dict]:
    """Several purchases at one merchant within a short window, each under an approval limit,
    that together exceed it."""
    cfg = policy.get("split_detection", {})
    cats = set(cfg.get("categories", []))
    window = int(cfg.get("window_days", 3))
    frac = float(cfg.get("min_piece_fraction", 0.25))
    limits = sorted(policy.approval_limits(), reverse=True)
    exclude_lines = exclude_lines or set()
    sub = df[df["category"].isin(cats) & ~df["line_id"].isin(exclude_lines)].copy()
    if sub.empty:
        return []
    sub["_m"] = sub["merchant"].map(normalize_merchant)
    flags, seen = [], set()
    for (emp, _m), g in sub.groupby(["employee_id", "_m"]):
        g = g.sort_values(["date", "line_id"])
        recs = g.to_dict("records")
        clusters, cur = [], [recs[0]]
        for r in recs[1:]:
            if (r["date"] - cur[0]["date"]).days <= window:
                cur.append(r)
            else:
                clusters.append(cur)
                cur = [r]
        clusters.append(cur)
        for cl in clusters:
            for limit in limits:
                pieces = [r for r in cl if frac * limit <= r["amount"] <= limit]
                total = sum(r["amount"] for r in pieces)
                if len(pieces) >= 2 and total > limit:
                    key = pieces[0]["line_id"]
                    for r in pieces:
                        if r["line_id"] in seen:
                            continue
                        seen.add(r["line_id"])
                        flags.append(_flag(r, "split_transaction", policy,
                                           f"{len(pieces)} claims at '{r['merchant']}' total {total:.2f} > "
                                           f"approval limit {limit:.0f}", key))
                    break
    return flags


# ------------------------------------------------------------- round numbers
def detect_round_amounts(df: pd.DataFrame, policy: Policy) -> list[dict]:
    cfg = policy.get("round_number", {})
    mn = float(cfg.get("min_amount", 20))
    mult = float(cfg.get("multiple_of", 10))
    excl = set(cfg.get("exclude_categories", []))
    flags = []
    for row in df.to_dict("records"):
        if row["category"] in excl or row["amount"] < mn:
            continue
        cents = round(row["amount"] * 100)
        if cents % round(mult * 100) == 0:
            flags.append(_flag(row, "round_amount", policy, f"suspiciously round amount {row['amount']:.2f}",
                               row["line_id"]))
    return flags


# ------------------------------------------------------------------ Benford
def first_digit(x: float) -> int:
    if x is None or not np.isfinite(x) or x <= 0:
        return 0
    s = f"{x:.10e}"
    return int(s[0])


def digit_counts(amounts) -> np.ndarray:
    d = np.array([first_digit(float(a)) for a in amounts])
    return np.array([(d == k).sum() for k in range(1, 10)], dtype=float)


def mad_vs(observed_counts: np.ndarray, expected_props: np.ndarray) -> float:
    n = observed_counts.sum()
    if n == 0:
        return float("nan")
    return float(np.mean(np.abs(observed_counts / n - expected_props)))


def nigrini_conformity(mad: float) -> str:
    """Nigrini's first-digit MAD thresholds."""
    if mad < 0.006:
        return "close conformity"
    if mad < 0.012:
        return "acceptable conformity"
    if mad < 0.015:
        return "marginally acceptable conformity"
    return "nonconformity"


def benford_global(df: pd.DataFrame) -> dict:
    counts = digit_counts(df["amount"])
    mad = mad_vs(counts, BENFORD)
    return dict(counts=counts.tolist(), observed=(counts / counts.sum()).tolist(), expected=BENFORD.tolist(),
                mad=mad, conformity=nigrini_conformity(mad), n=int(counts.sum()))


def benford_by_employee(df: pd.DataFrame, policy: Policy) -> pd.DataFrame:
    """Compare each employee's first-digit distribution with the organisation's own baseline.

    Expense data is shaped by caps and categories, so the org-wide distribution is a fairer
    reference than the theoretical Benford curve; the theoretical MAD is reported too.
    """
    cfg = policy.get("benford", {})
    min_n = int(cfg.get("min_lines", 20))
    alpha = float(cfg.get("p_value", 0.001))
    pop = digit_counts(df["amount"])
    pop_p = (pop + 0.5) / (pop + 0.5).sum()
    rows = []
    for emp, g in df.groupby("employee_id"):
        c = digit_counts(g["amount"])
        n = int(c.sum())
        if n < min_n:
            rows.append(dict(employee_id=emp, n=n, chi2=np.nan, p_value=np.nan, mad_benford=mad_vs(c, BENFORD),
                             top_digit=int(np.argmax(c)) + 1 if n else 0, flagged=False))
            continue
        chi2, p = stats.chisquare(c, pop_p * n)
        rows.append(dict(employee_id=emp, n=n, chi2=float(chi2), p_value=float(p), mad_benford=mad_vs(c, BENFORD),
                         top_digit=int(np.argmax(c)) + 1, flagged=bool(p < alpha)))
    return pd.DataFrame(rows)
