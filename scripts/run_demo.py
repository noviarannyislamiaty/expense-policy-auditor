"""Run the full demo: audit the committed data, evaluate against ground truth, write outputs/,
and a multi-seed robustness table (outputs/multi_seed_metrics.csv)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import pandas as pd  # noqa: E402

from expense_auditor.auditor import run_audit  # noqa: E402
from expense_auditor.cli import main  # noqa: E402
from expense_auditor.data_gen import generate  # noqa: E402
from expense_auditor.evaluate import evaluate  # noqa: E402
from expense_auditor.qa import PolicyQA  # noqa: E402

if __name__ == "__main__":
    main(["audit", "--evaluate", "--out", str(ROOT / "outputs")])
    rows = []
    for seed in range(1, 6):
        ds = generate(seed=seed)
        ev = evaluate(run_audit(ds.expenses, ds.leave), ds.ground_truth)
        ev.insert(0, "seed", seed)
        rows.append(ev)
    multi = pd.concat(rows)
    multi.to_csv(ROOT / "outputs" / "multi_seed_metrics.csv", index=False)
    agg = multi.groupby("violation_type")[["precision", "recall", "f1"]].agg(["mean", "min"]).round(3)
    print("\nMulti-seed (1-5) detection metrics:\n", agg.to_string())
    qa = PolicyQA()
    qs = ["Is a receipt required for an $80 taxi?", "What is the hotel cap in London?",
          "Do I need a receipt for an $80 dinner?", "Can I claim a taxi on Saturday?",
          "Can I expense beer with my team?", "How much is mileage reimbursed?",
          "Who must approve a $1,500 laptop?"]
    with open(ROOT / "outputs" / "policy_qa_examples.md", "w", encoding="utf-8") as f:
        f.write("# Policy Q&A examples (offline TF-IDF mode)\n\n")
        for q in qs:
            a = qa.answer(q)
            f.write(f"**Q:** {q}\n\n**Section:** {a['section']} (score {a['score']})\n\n> {a['answer']}\n\n")
            print(f"Q: {q} -> {a['section']} ({a['score']})")
