# Ombudsman complaint intelligence: will this complaint be upheld?

[![tests](https://github.com/TilakHeble/ombudsman-complaint-intelligence/actions/workflows/tests.yml/badge.svg)](https://github.com/TilakHeble/ombudsman-complaint-intelligence/actions/workflows/tests.yml)

When a customer takes a complaint about a bank, lender or card provider to the **Financial Ombudsman Service**,
an ombudsman decides whether the firm treated them fairly. Every final decision is published: about 380,000
since 2013, each with the customer's complaint, what happened, the ombudsman's reasoning and the outcome.

This project uses those decisions to build the kind of tool a bank's complaints and Consumer Duty teams use:

1. **Outcome prediction.** From the complaint text alone, how likely is the Ombudsman to uphold it?
   A fine-tuned transformer is compared with TF-IDF and linear baselines.
2. **Root causes and vulnerability.** What is the complaint about (scam, irresponsible lending, account
   closure, mortgage arrears...), and does the customer show signs of vulnerability?
3. **Similar past decisions.** Semantic search over past decisions, so a case handler can see how the
   Ombudsman decided comparable complaints.

> **Status: in progress.** Part 1 (data collection and the leakage-safe text pipeline) is here.
> Part 2 (models) and part 3 (similar-decision search and dashboard) follow.

## Data

* **Source:** [Financial Ombudsman Service decisions database](https://www.financial-ombudsman.org.uk/businesses/resolving-complaint/ombudsman-decisions).
  Decisions are anonymised by the Ombudsman before publication.
* **Scope:** banking, credit and mortgages, January 2022 to September 2026.
* **Sample:** a stratified random sample of 200 decisions a month (random result pages within each month), plus
  the total and upheld counts for every month, so the sample can be checked against the population.

## Avoiding leakage

A decision document contains its own answer. The model input is built only from the **complaint** and **what
happened** sections, and any sentence that reveals the outcome is removed: the investigator's view, the
provisional decision, "I uphold", and the ombudsman's own opinions. The ombudsman's reasoning and final
decision are never used as input. They are used only to check the published outcome labels.

## Repository

```
src/fos_complaints/   collect (listing + PDF text), parse (sections, leakage filter), dataset (modelling table)
scripts/              collect.py entry point, notebook tools
tests/                unit tests on synthetic decisions and a saved listing page
```

## Reproduce

```bash
pip install -r requirements.txt
python scripts/collect.py --start 2022-01 --end 2026-09 --per-month 200   # ~11,000 decisions, about an hour
PYTHONPATH=src python -m fos_complaints.dataset                            # parse and build the table
pytest -q
```
