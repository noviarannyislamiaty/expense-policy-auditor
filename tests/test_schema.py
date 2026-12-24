import pandas as pd
import pytest

from expense_auditor.schema import SchemaError, normalize_expenses, normalize_leave


def test_missing_required_column(mk, fr):
    df = fr(mk()).drop(columns=["amount"])
    with pytest.raises(SchemaError):
        normalize_expenses(df)


def test_optional_columns_get_defaults():
    df = pd.DataFrame([dict(line_id="a", report_id="r", employee_id="e", date="2026-01-05",
                            category="Taxi", merchant="X", amount="12.5")])
    out = normalize_expenses(df)
    assert out.loc[0, "category"] == "taxi"
    assert out.loc[0, "receipt_attached"] == 0
    assert out.loc[0, "amount"] == 12.5


def test_bad_date_rejected(mk, fr):
    with pytest.raises(SchemaError):
        normalize_expenses(fr(mk(date="not-a-date")))


def test_negative_amount_rejected(mk, fr):
    with pytest.raises(SchemaError):
        normalize_expenses(fr(mk(amount=-1)))


def test_duplicate_line_ids_rejected(mk, fr):
    with pytest.raises(SchemaError):
        normalize_expenses(fr(mk(), mk()))


def test_leave_none_gives_empty_frame():
    assert normalize_leave(None).empty


def test_leave_end_before_start_rejected():
    with pytest.raises(SchemaError):
        normalize_leave(pd.DataFrame([dict(employee_id="E1", start_date="2026-02-10", end_date="2026-02-01")]))
