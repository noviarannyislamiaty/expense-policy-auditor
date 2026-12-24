"""Outputs: Excel audit workbook, CSV of flags and PNG charts."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from openpyxl import Workbook  # noqa: E402
from openpyxl.styles import Alignment, Font, PatternFill  # noqa: E402
from openpyxl.utils import get_column_letter  # noqa: E402

from .auditor import AuditResult  # noqa: E402
from .detectors import BENFORD  # noqa: E402

HIGHLIGHT = {"high": "F8CBAD", "medium": "FFE699", "low": "E2EFDA"}
FLAG_FILL = "F8CBAD"
HEADER_FILL = "1F3864"


def _write_df(ws, df: pd.DataFrame) -> None:
    ws.append(list(df.columns))
    for c in ws[1]:
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor=HEADER_FILL)
    for row in df.itertuples(index=False):
        ws.append([v.isoformat()[:10] if hasattr(v, "isoformat") else v for v in row])
    for i, col in enumerate(df.columns, start=1):
        width = max([len(str(col))] + [len(str(v)) for v in df[col].head(200)])
        ws.column_dimensions[get_column_letter(i)].width = min(60, width + 2)
    ws.freeze_panes = "A2"


def lines_with_flags(result: AuditResult) -> pd.DataFrame:
    agg = (result.flags.groupby("line_id")
           .agg(violations=("violation_type", lambda s: ", ".join(sorted(set(s)))),
                line_severity=("severity", "sum")).reset_index())
    out = result.expenses.merge(agg, on="line_id", how="left")
    out["violations"] = out["violations"].fillna("")
    out["line_severity"] = out["line_severity"].fillna(0).astype(int)
    out["flagged"] = out["violations"] != ""
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    return out


def write_excel(result: AuditResult, path: str | Path, evaluation: pd.DataFrame | None = None) -> Path:
    path = Path(path)
    wb = Workbook()
    ws = wb.active
    ws.title = "Summary"
    s = result.summary()
    ws.append(["Copperline Consulting Group (fictional) - Expense Policy Audit"])
    ws["A1"].font = Font(bold=True, size=14)
    ws.append([])
    for k in ("lines", "reports", "employees", "total_amount", "flags", "flagged_lines", "flagged_amount",
              "benford_global_mad", "benford_global_conformity"):
        ws.append([k.replace("_", " ").title(), s[k]])
    ws.append(["Benford Flagged Employees", ", ".join(s["benford_flagged_employees"]) or "none"])
    ws.append([])
    ws.append(["Violation type", "Count"])
    for c in ws[ws.max_row]:
        c.font = Font(bold=True)
    for k, v in sorted(s["violations_by_type"].items(), key=lambda kv: -kv[1]):
        ws.append([k, v])
    ws.append([])
    ws.append(["Risk band", "Reports"])
    for c in ws[ws.max_row]:
        c.font = Font(bold=True)
    for band in ("high", "medium", "low"):
        ws.append([band, s["risk_bands"].get(band, 0)])
        ws.cell(ws.max_row, 1).fill = PatternFill("solid", fgColor=HIGHLIGHT[band])
    ws.column_dimensions["A"].width = 32
    ws.column_dimensions["B"].width = 40

    ws_r = wb.create_sheet("Reports")
    _write_df(ws_r, result.reports)
    band_col = list(result.reports.columns).index("risk_band") + 1
    for r in range(2, ws_r.max_row + 1):
        band = ws_r.cell(r, band_col).value
        if band in ("high", "medium"):
            fill = PatternFill("solid", fgColor=HIGHLIGHT[band])
            for c in range(1, ws_r.max_column + 1):
                ws_r.cell(r, c).fill = fill

    ws_l = wb.create_sheet("Lines")
    lines = lines_with_flags(result)
    _write_df(ws_l, lines)
    flag_col = list(lines.columns).index("flagged") + 1
    fill = PatternFill("solid", fgColor=FLAG_FILL)
    for r in range(2, ws_l.max_row + 1):
        if ws_l.cell(r, flag_col).value:
            for c in range(1, ws_l.max_column + 1):
                ws_l.cell(r, c).fill = fill

    ws_f = wb.create_sheet("Flags")
    _write_df(ws_f, result.flags)
    ws_b = wb.create_sheet("Benford")
    _write_df(ws_b, result.employee_benford.sort_values("p_value"))
    if evaluation is not None:
        ws_e = wb.create_sheet("Detection metrics")
        _write_df(ws_e, evaluation)
    for w in wb.worksheets:
        for row in w.iter_rows(min_row=1, max_row=1):
            for c in row:
                c.alignment = Alignment(vertical="center")
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    return path


def write_csv(result: AuditResult, out_dir: str | Path) -> list[Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    p1, p2 = out / "flags.csv", out / "report_risk_scores.csv"
    result.flags.to_csv(p1, index=False)
    result.reports.to_csv(p2, index=False)
    return [p1, p2]


def chart_violations(result: AuditResult, path: str | Path) -> Path:
    counts = result.flags["violation_type"].value_counts().sort_values()
    fig, ax = plt.subplots(figsize=(8, 5.2))
    ax.barh(counts.index, counts.values, color="#2F5597")
    for i, v in enumerate(counts.values):
        ax.text(v + 0.5, i, str(v), va="center", fontsize=9, color="#333333")
    ax.set_xlabel("Flags")
    ax.set_title("Policy flags by type", loc="left", fontsize=12)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return Path(path)


def chart_benford(result: AuditResult, path: str | Path, employee_id: str | None = None) -> Path:
    from .detectors import digit_counts

    g = result.benford_global
    digits = list(range(1, 10))
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.bar([d - 0.2 for d in digits], g["observed"], width=0.4, color="#2F5597", label="All claims (observed)")
    if employee_id:
        c = digit_counts(result.expenses.loc[result.expenses["employee_id"] == employee_id, "amount"])
        ax.bar([d + 0.2 for d in digits], c / c.sum(), width=0.4, color="#C55A11", label=f"{employee_id} (flagged)")
    ax.plot(digits, BENFORD, "o-", color="#222222", label="Benford expected")
    ax.set_xticks(digits)
    ax.set_xlabel("First digit")
    ax.set_ylabel("Share of claims")
    ax.set_title(f"First-digit test - org MAD {g['mad']:.4f} ({g['conformity']})", loc="left", fontsize=11)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return Path(path)


def chart_risk(result: AuditResult, path: str | Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(result.reports["risk_score"], bins=range(0, 105, 5), color="#2F5597", edgecolor="white")
    bands = result.policy.get("risk_bands", {"medium": 25, "high": 50})
    for name in ("medium", "high"):
        ax.axvline(bands[name], color="#C55A11", ls="--", lw=1)
        ax.text(bands[name] + 1, ax.get_ylim()[1] * 0.9, name, color="#C55A11")
    ax.set_xlabel("Report risk score (0-100)")
    ax.set_ylabel("Reports")
    ax.set_title("Distribution of report risk scores", loc="left", fontsize=12)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return Path(path)


def write_all(result: AuditResult, out_dir: str | Path, evaluation: pd.DataFrame | None = None) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files = {"excel": write_excel(result, out / "audit_workbook.xlsx", evaluation)}
    files["csv"] = write_csv(result, out)
    flagged = result.employee_benford.loc[result.employee_benford["flagged"]].sort_values("p_value")
    emp = flagged["employee_id"].iloc[0] if len(flagged) else None
    files["charts"] = [chart_violations(result, out / "violations_by_type.png"),
                       chart_benford(result, out / "benford_first_digit.png", emp),
                       chart_risk(result, out / "risk_score_distribution.png")]
    summary = result.summary()
    if evaluation is not None:
        summary["detection_metrics"] = evaluation.to_dict("records")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    files["summary"] = out / "summary.json"
    return files
