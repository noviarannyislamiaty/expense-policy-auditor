# Expense Report Policy Auditor

Rules engine and anomaly detectors that check every employee expense line against a travel & expense policy, score each report for risk, and hand finance a highlighted Excel audit workbook.

> **Client (fictional):** Copperline Consulting Group, a mid-sized consulting firm. All employees, merchants and data in this repository are synthetic.

## Client problem

Copperline's finance team checks thousands of expense claims by hand against a 12-section T&E policy. Reviews are slow and inconsistent. The checks that matter most (the same receipt claimed twice under a slightly different merchant name, one purchase split into several claims to stay under an approval limit, claims dated during approved leave) are the hardest to spot by eye.

## Solution

* **Policy as data**: `data/policy.json` holds per-diem limits by city tier, hotel nightly caps, the receipt threshold, mileage rate, alcohol and entertainment rules, weekend rules, approval levels, and the severity of each violation. A `.yaml` policy also works if PyYAML is installed. Finance can change a limit without touching code.
* **Rules engine** (`rules.py`) evaluates every line, plus each employee-day for meal per diems:
  hotel over cap, missing receipt, alcohol without a client, entertainment without attendees or over the per-head cap, weekend claims without justification, mileage over-claims, insufficient approval level, meals over per diem, and claims dated during leave.
* **Detectors** (`detectors.py`):
  * duplicate claims: same employee, date and amount, with fuzzy merchant matching (normalisation + `difflib` similarity ≥ 0.80, so `Harborview Hotel` ≈ `HARBORVIEW HOTEL` ≈ `Harborview Htl`)
  * split transactions: several claims at one merchant within 3 days, each under an approval limit, that together exceed it
  * round-number amounts (low-severity review signal)
  * first-digit (Benford) test: an org-wide MAD against Benford, with Nigrini's conformity bands, plus a per-employee chi-square test against the organisation's own digit baseline
* **Risk score per report** (0–100): severity-weighted, with diminishing returns for repeated hits of one type, and human-readable reasons. Reports fall into low, medium or high bands.
* **Policy Q&A**: offline, deterministic TF-IDF retrieval over `data/policy.md` that returns the matching section verbatim. An optional `LLMAdapter` for an OpenAI-compatible API is included but **untested**.
* **Outputs**: Excel workbook (Summary, Reports, Lines, Flags, Benford and Detection-metrics sheets, with flagged rows and high- or medium-risk reports highlighted), CSVs, PNG charts and a JSON summary.
* **Interfaces**: CLI and a FastAPI service (`/health`, `/audit`, `/ask`).

## Architecture

```
 data/expenses.csv   data/leave.csv   data/policy.json        data/policy.md
        |                  |                 |                        |
        v                  v                 v                        v
  schema.normalize_* ------+------> policy.Policy             qa.PolicyQA (TF-IDF)
        |                                    |                  |        \
        v                                    v                  |   LLMAdapter (optional, UNTESTED)
  +-----------------------------------------------------+       |
  | auditor.run_audit                                   |       |
  |  rules.line_rules / per_diem_rule / leave_rule      |       |
  |  detectors.detect_duplicates -> detect_splits       |       |
  |  detectors.detect_round_amounts                     |       |
  |  detectors.benford_by_employee / benford_global     |       |
  |  score_reports  -> risk score + reasons per report  |       |
  +-----------------------------------------------------+       |
        |                    |                    |             |
        v                    v                    v             v
  reporting.write_all    evaluate.evaluate     api.py (FastAPI: /audit, /ask, /health)
  (xlsx, csv, png, json) (precision/recall)    cli.py (generate | audit | ask)
```

## How to run

Python 3.13 with numpy, pandas, scikit-learn, scipy, matplotlib, openpyxl, fastapi, pydantic, httpx and pytest (see `requirements.txt`).

```bash
python3 scripts/generate_data.py                 # regenerate data/ (seed 42)
python3 -m expense_auditor.cli audit --evaluate  # audit + metrics -> outputs/
python3 -m expense_auditor.cli ask "Who must approve a \$1,500 laptop?"
python3 scripts/run_demo.py                      # full demo, incl. a 5-seed robustness table
python3 -m pytest -q                             # tests
# API (needs uvicorn, not included):  uvicorn expense_auditor.api:app
```

## Synthetic data

`expense_auditor/data_gen.py` (seed 42) builds 80 employees with leave periods and 3–5 business trips each (flights or mileage, hotels, meals, taxis, client entertainment), plus office and software purchases: **4,961 lines in 711 reports**. Clean claims follow the policy. The generator then injects **343 labelled violations** of 14 types (40 meals over per diem, 30 duplicates, 20 split purchases, 3 employees padding taxi claims just under the receipt threshold, and so on) into `data/ground_truth.csv`. It also adds **legitimate look-alikes** that are *not* labelled: 20 flat-fee round parking charges, 10 same-day same-amount taxi pairs at different firms, and 8 identical monthly subscriptions.

## Measured demo results (seed 42, `python3 scripts/run_demo.py`)

| Metric | Value |
|---|---|
| Lines / reports / employees audited | 4,961 / 711 / 80 |
| Audit run time (laptop-class CPU, rules + detectors) | about 1.1 s |
| Flags raised / lines flagged | 388 / 388 |
| Amount on flagged lines | $90,312.33 of $487,886.01 |
| Reports by risk band | 13 high, 100 medium, 598 low |
| Org-wide first-digit MAD vs Benford | 0.0149 (Nigrini: marginally acceptable) |

Detection against the injected ground truth (unit = line, except per-diem = employee-day, duplicates = pair, Benford = employee):

| Violation type | Truth | TP | FP | FN | Precision | Recall |
|---|---|---|---|---|---|---|
| duplicate_claim (fuzzy merchant) | 30 | 30 | 0 | 0 | 1.000 | 1.000 |
| split_transaction (lines) | 45 | 45 | 3 | 0 | 0.938 | 1.000 |
| benford_anomaly (employees) | 3 | 3 | 1 | 0 | 0.750 | 1.000 |
| round_amount | 30 | 30 | 20 | 0 | 0.600 | 1.000 |
| 10 deterministic rule types | 290 | 290 | 0 | 0 | 1.000 | 1.000 |
| **All (micro)** | **368** | **368** | **24** | **0** | **0.939** | **1.000** |

Over 5 other seeds (1–5, `outputs/multi_seed_metrics.csv`), micro precision was 0.938–0.943 and micro recall 0.997–1.000. Split detection averaged 0.936 precision (min 0.915) and 0.995 recall (min 0.977).

How to read these numbers:
* The deterministic rules check what the generator injected, so their 100% shows the rules are implemented correctly. It is **not** evidence of accuracy on real, messier data.
* The 20 round-number false positives are the flat-fee parking decoys. Round amounts are a low-severity review signal, not a violation.
* The 3 split false positives are genuine, separate same-vendor office purchases a few days apart. A human reviewer would need to clear them.
* The single Benford false positive (E025) is an employee whose digit mix is skewed by several large split software purchases, so the flag still points at a real problem.

Policy Q&A examples are in `outputs/policy_qa_examples.md`. One honest miss: *"Do I need a receipt for an $80 dinner?"* ranks *Meals and per diem* first and *Receipts* second.

### Demo outputs (`outputs/`)
`audit_workbook.xlsx`, `flags.csv`, `report_risk_scores.csv`, `summary.json`, `multi_seed_metrics.csv`, `policy_qa_examples.md`, and the charts `violations_by_type.png`, `benford_first_digit.png` and `risk_score_distribution.png`.

## What is tested / not tested

**Tested** (110 pytest tests, `python3 -m pytest -q`):
* policy loading and validation, tier lookups, approval-level boundaries
* input schema validation (missing columns, bad dates, negative amounts, duplicate IDs, leave ranges)
* every rule, with a positive and a negative or boundary case
* fuzzy merchant matching, duplicates, splits (both approval limits, the time window, category filter, duplicate exclusion), round numbers, first-digit extraction, MAD bands, the Benford test on log-uniform data, and detection of a fabricated employee
* risk scoring (accumulation, diminishing returns, cap at 100), generator determinism and injection counts
* minimum recall and precision floors on the committed data and on another seed
* Q&A retrieval for 6 questions, the fallback answer, and a custom document
* the Excel workbook (sheets, highlighted rows, row count), PNG validity, CLI `generate`/`audit`/`ask`, and the FastAPI endpoints via `TestClient`

**Not tested or not claimed:**
* No real expense data was used. All metrics come from synthetic data with injected violations, and real-world precision will be lower.
* `LLMAdapter` (real LLM API) has never been called and is marked UNTESTED in code.
* The API was tested in-process with `TestClient` only. It was not served with uvicorn or load-tested.
* Currency conversion, multi-currency claims, receipt OCR and integration with expense systems are out of scope.
* YAML policy loading needs PyYAML, which was not installed here, so that path is untested. JSON is tested.
