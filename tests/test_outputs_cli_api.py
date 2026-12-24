import json

import pytest
from fastapi.testclient import TestClient
from openpyxl import load_workbook

from expense_auditor.api import app
from expense_auditor.cli import main
from expense_auditor.reporting import write_all


@pytest.fixture(scope="module")
def outdir(tmp_path_factory, committed_result):
    out = tmp_path_factory.mktemp("out")
    write_all(committed_result, out)
    return out


def test_outputs_written(outdir):
    for name in ("audit_workbook.xlsx", "flags.csv", "report_risk_scores.csv", "violations_by_type.png",
                 "benford_first_digit.png", "risk_score_distribution.png", "summary.json"):
        assert (outdir / name).stat().st_size > 0, name


def test_png_files_are_valid(outdir):
    for name in ("violations_by_type.png", "benford_first_digit.png"):
        assert (outdir / name).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_workbook_sheets_and_highlight(outdir, committed_result):
    wb = load_workbook(outdir / "audit_workbook.xlsx")
    assert wb.sheetnames[:5] == ["Summary", "Reports", "Lines", "Flags", "Benford"]
    ws = wb["Lines"]
    header = [c.value for c in ws[1]]
    fcol = header.index("flagged") + 1
    flagged_rows = [r for r in range(2, ws.max_row + 1) if ws.cell(r, fcol).value]
    assert len(flagged_rows) == len(committed_result.flagged_line_ids())
    assert ws.cell(flagged_rows[0], 1).fill.fgColor.rgb.endswith("F8CBAD")
    assert ws.max_row - 1 == len(committed_result.expenses)


def test_summary_json(outdir):
    s = json.loads((outdir / "summary.json").read_text())
    assert s["lines"] > 2000 and "violations_by_type" in s


def test_cli_generate_and_audit(tmp_path, capsys):
    data = tmp_path / "data"
    assert main(["generate", "--seed", "5", "--employees", "12", "--out", str(data)]) == 0
    assert main(["audit", "--expenses", str(data / "expenses.csv"), "--leave", str(data / "leave.csv"),
                 "--truth", str(data / "ground_truth.csv"), "--evaluate", "--out", str(tmp_path / "o")]) == 0
    out = capsys.readouterr().out
    assert "ALL (micro)" in out and (tmp_path / "o" / "audit_workbook.xlsx").exists()


def test_cli_ask(capsys):
    assert main(["ask", "What is the mileage rate?"]) == 0
    assert "5. Mileage" in capsys.readouterr().out


client = TestClient(app)


def test_api_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_api_audit_flags_violations(mk):
    lines = [mk(line_id="A", amount=95.5, receipt_attached=0), mk(line_id="B", merchant="GRIDLINE CABS", amount=95.5,
                                                                   receipt_attached=0),
             mk(line_id="C", date="2026-02-03", amount=20.12)]
    leave = [dict(employee_id="E1", start_date="2026-02-01", end_date="2026-02-05")]
    r = client.post("/audit", json={"lines": lines, "leave": leave})
    assert r.status_code == 200
    types = {f["violation_type"] for f in r.json()["flags"]}
    assert {"missing_receipt", "duplicate_claim", "on_leave"} <= types
    assert r.json()["reports"][0]["risk_score"] > 0


def test_api_rejects_empty_and_invalid(mk):
    assert client.post("/audit", json={"lines": []}).status_code == 422
    assert client.post("/audit", json={"lines": [mk(amount=-3)]}).status_code == 422
    assert client.post("/audit", json={"lines": [mk(date="bad")]}).status_code == 422


def test_api_ask():
    r = client.post("/ask", json={"question": "Can I expense wine with colleagues?"})
    assert r.status_code == 200 and r.json()["section"] == "6. Alcohol"
