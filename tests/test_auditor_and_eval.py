import pandas as pd

from expense_auditor.auditor import run_audit
from expense_auditor.data_gen import INJECTION_COUNTS, generate
from expense_auditor.evaluate import evaluate


def test_generated_dataset_shape(dataset):
    e = dataset.expenses
    assert len(e) >= 2000
    assert e["employee_id"].nunique() == 80
    assert e["line_id"].is_unique


def test_generation_is_deterministic(policy):
    a = generate(policy, seed=3, n_employees=10)
    b = generate(policy, seed=3, n_employees=10)
    pd.testing.assert_frame_equal(a.expenses, b.expenses)
    assert not a.expenses.equals(generate(policy, seed=4, n_employees=10).expenses)


def test_ground_truth_counts_match_injection_plan(dataset):
    counts = dataset.ground_truth["violation_type"].value_counts().to_dict()
    for vtype, n in INJECTION_COUNTS.items():
        assert counts.get(vtype, 0) == n, vtype


def test_committed_data_matches_seed_42(committed, dataset):
    exp, _, truth = committed
    assert len(exp) == len(dataset.expenses)
    assert len(truth) == len(dataset.ground_truth)


def test_clean_employee_subset_has_few_flags(policy, mk, fr):
    lines = [mk(line_id=f"L{i}", amount=20 + i + 0.37, date=f"2026-03-{2 + i:02d}") for i in range(4)]
    res = run_audit(fr(*lines), None, policy)
    assert res.flags.empty
    assert res.reports.loc[0, "risk_score"] == 0 and res.reports.loc[0, "risk_band"] == "low"


def test_risk_score_accumulates_and_caps(policy, mk, fr):
    lines = [mk(line_id=f"L{i}", amount=90 + i + 0.11, receipt_attached=0, date="2026-03-07") for i in range(12)]
    res = run_audit(fr(*lines), None, policy)
    r = res.reports.iloc[0]
    assert r["risk_score"] == 100 and r["risk_band"] == "high"
    assert "missing_receipt x12" in r["reasons"] and "weekend_unjustified" in r["reasons"]


def test_risk_score_diminishing_returns(policy, mk, fr):
    one = run_audit(fr(mk(amount=80.5, receipt_attached=0)), None, policy).reports.iloc[0]["risk_score"]
    two = run_audit(fr(mk(amount=80.5, receipt_attached=0),
                       mk(line_id="L2", amount=81.5, receipt_attached=0)), None, policy).reports.iloc[0]["risk_score"]
    assert one == 10 and two == 15


def test_reports_sorted_by_risk(committed_result):
    s = committed_result.reports["risk_score"].tolist()
    assert s == sorted(s, reverse=True)


def test_summary_consistency(committed_result):
    s = committed_result.summary()
    assert s["flags"] == sum(s["violations_by_type"].values())
    assert sum(s["risk_bands"].values()) == s["reports"]
    assert 0 < s["flagged_amount"] < s["total_amount"]


def test_measured_recall_and_precision_on_committed_data(committed_result, committed):
    ev = evaluate(committed_result, committed[2]).set_index("violation_type")
    assert ev.loc["ALL (micro)", "recall"] >= 0.95
    assert ev.loc["ALL (micro)", "precision"] >= 0.90
    assert ev.loc["duplicate_claim", "recall"] >= 0.9
    assert ev.loc["split_transaction", "recall"] >= 0.9
    assert ev.loc["benford_anomaly", "recall"] == 1.0


def test_round_amount_precision_reflects_decoys(committed_result, committed):
    # flat-fee parking decoys are legitimately round, so round-number flags are review signals only
    ev = evaluate(committed_result, committed[2]).set_index("violation_type")
    assert ev.loc["round_amount", "fp"] >= 15
    assert ev.loc["round_amount", "precision"] < 0.8


def test_evaluate_counts_misses(committed_result, committed):
    truth = committed[2].copy()
    extra = pd.DataFrame([dict(violation_type="on_leave", key="LX", line_ids="LXXXXX", employee_id="E001")])
    ev = evaluate(committed_result, pd.concat([truth, extra])).set_index("violation_type")
    assert ev.loc["on_leave", "fn"] == 1


def test_generalises_to_other_seed(policy):
    ds = generate(policy, seed=11, n_employees=40)
    ev = evaluate(run_audit(ds.expenses, ds.leave, policy), ds.ground_truth).set_index("violation_type")
    assert ev.loc["ALL (micro)", "recall"] >= 0.95
