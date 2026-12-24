import copy
import json

import pytest

from expense_auditor.policy import Policy, PolicyError, load_policy


def test_load_default_policy(policy):
    assert policy.get("currency") == "USD"
    assert "Copperline" in policy.get("name")


@pytest.mark.parametrize("city,tier", [("London", "tier1"), ("chicago", "tier2"),
                                       ("Atlantis", "tier3")])
def test_tier_lookup(policy, city, tier):
    assert policy.tier_for_city(city) == tier


def test_per_diem_and_hotel_caps(policy):
    assert policy.per_diem("Tokyo") == 90.0
    assert policy.per_diem("Austin") == 70.0
    assert policy.hotel_cap("Omaha") == 140.0
    assert policy.hotel_cap("Singapore") == 300.0


@pytest.mark.parametrize("amount,level", [(250, "none"), (250.01, "manager"), (1000, "manager"),
                                          (1000.01, "director")])
def test_required_approval_boundaries(policy, amount, level):
    assert policy.required_approval(amount) == level


def test_approval_rank_handles_blank_and_unknown(policy):
    assert policy.approval_rank("") == 0
    assert policy.approval_rank(None) == 0
    assert policy.approval_rank("Director") == 2
    assert policy.approval_rank("ceo") == 0


def test_unknown_severity_defaults(policy):
    assert policy.severity("something_new") == 10
    assert policy.severity("duplicate_claim") == 30


def test_missing_keys_rejected(policy):
    raw = copy.deepcopy(policy.raw)
    del raw["meal_per_diem"]
    with pytest.raises(PolicyError):
        Policy(raw)


def test_tier_missing_in_caps_rejected(policy):
    raw = copy.deepcopy(policy.raw)
    del raw["hotel_nightly_cap"]["tier2"]
    with pytest.raises(PolicyError):
        Policy(raw)


def test_approval_levels_must_end_unbounded(policy):
    raw = copy.deepcopy(policy.raw)
    raw["approval_levels"][-1]["max_amount"] = 5000
    with pytest.raises(PolicyError):
        Policy(raw)


def test_load_policy_from_custom_json(tmp_path, policy):
    raw = copy.deepcopy(policy.raw)
    raw["receipt_required_above"] = 25
    p = tmp_path / "p.json"
    p.write_text(json.dumps(raw))
    assert load_policy(p).get("receipt_required_above") == 25
