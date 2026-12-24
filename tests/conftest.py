import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from expense_auditor.auditor import run_audit  # noqa: E402
from expense_auditor.data_gen import generate  # noqa: E402
from expense_auditor.io import read_expenses, read_leave, read_truth  # noqa: E402
from expense_auditor.policy import load_policy  # noqa: E402


@pytest.fixture(scope="session")
def root():
    return ROOT


@pytest.fixture(scope="session")
def policy():
    return load_policy()


@pytest.fixture(scope="session")
def dataset(policy):
    return generate(policy, seed=42)


@pytest.fixture(scope="session")
def committed():
    return read_expenses(), read_leave(), read_truth()


@pytest.fixture(scope="session")
def committed_result(committed, policy):
    exp, leave, _ = committed
    return run_audit(exp, leave, policy)


def make_line(**kw):
    base = dict(line_id="L1", report_id="R1", employee_id="E1", date="2026-03-04", category="taxi",
                merchant="Gridline Cabs", amount=25.55, city="Chicago", receipt_attached=1, miles=0.0,
                nights=0, attendees=0, client_attendees=0, approval_level="none", justification="",
                description="")
    base.update(kw)
    return base


def frame(*lines):
    return pd.DataFrame(list(lines))


@pytest.fixture
def mk():
    return make_line


@pytest.fixture
def fr():
    return frame
