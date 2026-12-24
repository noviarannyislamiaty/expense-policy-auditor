"""Regenerate the committed synthetic dataset in data/ (seed 42)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from expense_auditor.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(["generate", "--seed", "42"]))
