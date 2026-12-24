import pandas as pd

from expense_auditor import rules
from expense_auditor.schema import normalize_expenses, normalize_leave


def run_line(policy, fr, *lines):
    df = normalize_expenses(fr(*lines))
    return {f["violation_type"] for f in rules.line_rules(df, policy)}


def test_clean_taxi_has_no_flags(policy, mk, fr):
    assert run_line(policy, fr, mk()) == set()


def test_hotel_over_cap_uses_nightly_rate(policy, mk, fr):
    # 3 nights in London at 320/night > 300 cap
    assert "hotel_over_cap" in run_line(policy, fr, mk(category="hotel", city="London", nights=3, amount=960,
                                                        approval_level="manager"))


def test_hotel_under_cap_ok(policy, mk, fr):
    assert run_line(policy, fr, mk(category="hotel", city="London", nights=3, amount=870,
                                   approval_level="manager")) == set()


def test_hotel_cap_depends_on_tier(policy, mk, fr):
    line = mk(category="hotel", city="Boise", nights=1, amount=150)
    assert "hotel_over_cap" in run_line(policy, fr, line)


def test_missing_receipt_above_threshold(policy, mk, fr):
    assert "missing_receipt" in run_line(policy, fr, mk(amount=80, receipt_attached=0))


def test_receipt_exactly_at_threshold_not_required(policy, mk, fr):
    assert run_line(policy, fr, mk(amount=75.00, receipt_attached=0)) == set()


def test_mileage_exempt_from_receipt(policy, mk, fr):
    assert run_line(policy, fr, mk(category="mileage", miles=200, amount=134.0, receipt_attached=0)) == set()


def test_mileage_overclaim(policy, mk, fr):
    assert "mileage_overclaim" in run_line(policy, fr, mk(category="mileage", miles=100, amount=90.0))


def test_mileage_within_tolerance(policy, mk, fr):
    assert run_line(policy, fr, mk(category="mileage", miles=100, amount=67.01)) == set()


def test_alcohol_without_client(policy, mk, fr):
    assert "alcohol_not_allowed" in run_line(policy, fr, mk(category="alcohol", amount=40, client_attendees=0))


def test_alcohol_with_client_ok(policy, mk, fr):
    assert run_line(policy, fr, mk(category="alcohol", amount=40, attendees=3, client_attendees=1)) == set()


def test_entertainment_needs_attendees(policy, mk, fr):
    assert "entertainment_no_attendees" in run_line(policy, fr, mk(category="entertainment", amount=60))


def test_entertainment_per_head_cap(policy, mk, fr):
    out = run_line(policy, fr, mk(category="entertainment", amount=500, attendees=3, client_attendees=1,
                                  approval_level="manager"))
    assert out == {"entertainment_over_cap"}


def test_weekend_without_justification(policy, mk, fr):
    assert "weekend_unjustified" in run_line(policy, fr, mk(date="2026-03-07"))  # Saturday


def test_weekend_with_justification_ok(policy, mk, fr):
    assert run_line(policy, fr, mk(date="2026-03-08", justification="Client workshop")) == set()


def test_approval_insufficient(policy, mk, fr):
    assert "approval_insufficient" in run_line(policy, fr, mk(category="software", amount=1200,
                                                              approval_level="manager"))


def test_higher_approval_than_needed_ok(policy, mk, fr):
    assert run_line(policy, fr, mk(category="software", amount=300, approval_level="director")) == set()


def test_per_diem_rule_sums_meals_per_day(policy, mk, fr):
    df = normalize_expenses(fr(mk(line_id="a", category="meals", amount=40, city="Austin"),
                               mk(line_id="b", category="meals", amount=35.5, city="Austin"),
                               mk(line_id="c", category="meals", amount=60, city="Austin", date="2026-03-05")))
    flags = rules.per_diem_rule(df, policy)
    assert len(flags) == 1
    assert flags[0]["line_id"] == "a" and flags[0]["key"] == "E1|2026-03-04"


def test_per_diem_uses_most_generous_city(policy, mk, fr):
    df = normalize_expenses(fr(mk(line_id="a", category="meals", amount=50, city="Omaha"),
                               mk(line_id="b", category="meals", amount=30, city="Tokyo")))
    assert rules.per_diem_rule(df, policy) == []


def test_leave_rule(policy, mk, fr):
    df = normalize_expenses(fr(mk(line_id="a", date="2026-02-03"), mk(line_id="b", date="2026-02-20")))
    leave = normalize_leave(pd.DataFrame([dict(employee_id="E1", start_date="2026-02-01", end_date="2026-02-05")]))
    flags = rules.leave_rule(df, leave, policy)
    assert [f["line_id"] for f in flags] == ["a"]


def test_leave_rule_other_employee_unaffected(policy, mk, fr):
    df = normalize_expenses(fr(mk(employee_id="E2", date="2026-02-03")))
    leave = normalize_leave(pd.DataFrame([dict(employee_id="E1", start_date="2026-02-01", end_date="2026-02-05")]))
    assert rules.leave_rule(df, leave, policy) == []
