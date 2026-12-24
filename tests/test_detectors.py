import numpy as np
import pandas as pd
import pytest

from expense_auditor import detectors as d
from expense_auditor.schema import normalize_expenses


@pytest.mark.parametrize("a,b", [("Harborview Hotel", "HARBORVIEW HOTEL"), ("Gridline Cabs", "Gridline Cabs #2"),
                                 ("Paperhaus Supplies", "Paperhaus Supply Inc")])
def test_merchant_variants_match(a, b):
    assert d.merchant_similarity(a, b) >= 0.8


def test_different_merchants_do_not_match():
    assert d.merchant_similarity("Gridline Cabs", "Swiftline Taxi") < 0.8


def test_normalize_merchant_drops_noise():
    assert d.normalize_merchant("The Lumen Suites, Inc. #2") == "lumen suites"
    assert d.normalize_merchant("Maple Court Htl") == "maple court hotel"


def test_duplicate_detected_and_later_line_flagged(policy, mk, fr):
    df = normalize_expenses(fr(mk(line_id="L1", merchant="Gridline Cabs"), mk(line_id="L2", merchant="GRIDLINE CABS")))
    flags = d.detect_duplicates(df, policy)
    assert len(flags) == 1 and flags[0]["line_id"] == "L2" and flags[0]["key"] == "L1|L2"


def test_same_amount_different_merchant_not_duplicate(policy, mk, fr):
    df = normalize_expenses(fr(mk(line_id="L1"), mk(line_id="L2", merchant="Swiftline Taxi")))
    assert d.detect_duplicates(df, policy) == []


def test_same_merchant_different_day_not_duplicate(policy, mk, fr):
    df = normalize_expenses(fr(mk(line_id="L1"), mk(line_id="L2", date="2026-03-05")))
    assert d.detect_duplicates(df, policy) == []


def test_triplicate_flags_two_lines(policy, mk, fr):
    df = normalize_expenses(fr(mk(line_id="L1"), mk(line_id="L2"), mk(line_id="L3", merchant="Gridline Cabs Inc")))
    assert {f["line_id"] for f in d.detect_duplicates(df, policy)} == {"L2", "L3"}


def split_lines(mk, amounts, cat="office_supplies", merchant="DeskPoint Office", dates=None):
    dates = dates or ["2026-03-04"] * len(amounts)
    return [mk(line_id=f"S{i}", category=cat, merchant=merchant, amount=a, date=dt,
               approval_level="manager" if a > 250 else "none") for i, (a, dt) in enumerate(zip(amounts, dates))]


def test_split_under_manager_limit_detected(policy, mk, fr):
    df = normalize_expenses(fr(*split_lines(mk, [180.10, 170.55])))
    flags = d.detect_splits(df, policy)
    assert {f["line_id"] for f in flags} == {"S0", "S1"}
    assert "250" in flags[0]["detail"]


def test_split_under_director_limit_detected(policy, mk, fr):
    df = normalize_expenses(fr(*split_lines(mk, [820.0, 760.4, 450.2], cat="software", merchant="Bytewise Licensing",
                                           dates=["2026-03-04", "2026-03-05", "2026-03-06"])))
    flags = d.detect_splits(df, policy)
    assert len(flags) == 3 and "1000" in flags[0]["detail"]


def test_split_outside_window_not_detected(policy, mk, fr):
    df = normalize_expenses(fr(*split_lines(mk, [180.1, 170.5], dates=["2026-03-02", "2026-03-12"])))
    assert d.detect_splits(df, policy) == []


def test_small_pieces_ignored(policy, mk, fr):
    df = normalize_expenses(fr(*split_lines(mk, [30.0, 40.1, 35.2, 200.3])))
    assert d.detect_splits(df, policy) == []


def test_split_category_filter(policy, mk, fr):
    df = normalize_expenses(fr(*split_lines(mk, [180.1, 170.5], cat="taxi", merchant="Gridline Cabs")))
    assert d.detect_splits(df, policy) == []


def test_split_excludes_known_duplicates(policy, mk, fr):
    df = normalize_expenses(fr(*split_lines(mk, [180.1, 180.1])))
    assert d.detect_splits(df, policy, exclude_lines={"S1"}) == []


@pytest.mark.parametrize("amount,cat,flagged", [(50.0, "meals", True), (120.0, "taxi", True), (10.0, "taxi", False),
                                                (300.0, "hotel", False), (40.0, "mileage", False)])
def test_round_amounts(policy, mk, fr, amount, cat, flagged):
    df = normalize_expenses(fr(mk(amount=amount, category=cat, miles=100 if cat == "mileage" else 0,
                                  nights=1 if cat == "hotel" else 0)))
    assert bool(d.detect_round_amounts(df, policy)) is flagged


@pytest.mark.parametrize("x,digit", [(123.4, 1), (0.0456, 4), (0, 0), (float("nan"), 0)])
def test_first_digit(x, digit):
    assert d.first_digit(x) == digit


def test_benford_constants_sum_to_one():
    assert abs(d.BENFORD.sum() - 1) < 1e-12
    assert d.BENFORD[0] == pytest.approx(0.30103, abs=1e-5)


def test_benford_sample_conforms():
    rng = np.random.default_rng(0)
    x = 10 ** rng.uniform(0, 5, size=20000)  # log-uniform data follows Benford
    c = d.digit_counts(x)
    assert d.mad_vs(c, d.BENFORD) < 0.006


@pytest.mark.parametrize("mad,label", [(0.004, "close conformity"), (0.01, "acceptable conformity"),
                                       (0.013, "marginally acceptable conformity"), (0.03, "nonconformity")])
def test_nigrini_bands(mad, label):
    assert d.nigrini_conformity(mad) == label


def test_benford_by_employee_flags_fabricator(policy):
    rng = np.random.default_rng(1)
    rows = []
    for e in range(10):
        amts = 10 ** rng.uniform(0.5, 3, size=80)
        if e == 0:
            amts = rng.uniform(60, 75, size=80)
        rows += [dict(employee_id=f"E{e}", amount=float(a)) for a in amts]
    out = d.benford_by_employee(pd.DataFrame(rows), policy)
    assert out.loc[out["flagged"], "employee_id"].tolist() == ["E0"]


def test_benford_min_lines_respected(policy):
    out = d.benford_by_employee(pd.DataFrame([dict(employee_id="E1", amount=70.0)] * 5), policy)
    assert not out["flagged"].any() and np.isnan(out.loc[0, "p_value"])
