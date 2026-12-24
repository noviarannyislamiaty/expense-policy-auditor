"""Command line interface.

    python3 -m expense_auditor.cli generate --seed 42 --out data
    python3 -m expense_auditor.cli audit --out outputs [--evaluate]
    python3 -m expense_auditor.cli ask "Do I need a receipt for a $60 taxi?"
"""
from __future__ import annotations

import argparse
import json
import sys

from .auditor import run_audit
from .data_gen import generate, write_dataset
from .evaluate import evaluate
from .io import DATA_DIR, read_expenses, read_leave, read_truth
from .policy import PROJECT_ROOT, load_policy
from .qa import PolicyQA
from .reporting import write_all


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="expense-auditor", description="Expense report policy auditor")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate", help="generate the seeded synthetic dataset")
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--employees", type=int, default=80)
    g.add_argument("--out", default=str(DATA_DIR))
    a = sub.add_parser("audit", help="audit expenses and write workbook/CSV/charts")
    a.add_argument("--expenses", default=None)
    a.add_argument("--leave", default=None)
    a.add_argument("--policy", default=None)
    a.add_argument("--out", default=str(PROJECT_ROOT / "outputs"))
    a.add_argument("--evaluate", action="store_true", help="score detection against data/ground_truth.csv")
    a.add_argument("--truth", default=None)
    q = sub.add_parser("ask", help="ask a question about the policy (offline TF-IDF)")
    q.add_argument("question")
    q.add_argument("--doc", default=None)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "generate":
        ds = generate(load_policy(), seed=args.seed, n_employees=args.employees)
        write_dataset(ds, args.out)
        print(json.dumps(dict(lines=len(ds.expenses), employees=int(ds.employees.shape[0]),
                              reports=int(ds.expenses["report_id"].nunique()),
                              injected=int(len(ds.ground_truth)), out=args.out)))
        return 0
    if args.cmd == "audit":
        result = run_audit(read_expenses(args.expenses), read_leave(args.leave), load_policy(args.policy))
        ev = evaluate(result, read_truth(args.truth)) if args.evaluate else None
        files = write_all(result, args.out, ev)
        s = result.summary()
        print(f"Audited {s['lines']} lines / {s['reports']} reports / {s['employees']} employees")
        print(f"Flags: {s['flags']} on {s['flagged_lines']} lines (amount {s['flagged_amount']:.2f})")
        print(f"Risk bands: {s['risk_bands']}")
        if ev is not None:
            print(ev.to_string(index=False))
        print("Wrote:", ", ".join(str(p) for p in [files["excel"], *files["csv"], *files["charts"], files["summary"]]))
        return 0
    if args.cmd == "ask":
        print(json.dumps(PolicyQA(path=args.doc).answer(args.question), indent=2))
        return 0
    return 1  # pragma: no cover


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
