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

> **Status: in progress.** Part 1 (data collection, the leakage-safe text pipeline and data analysis) is here.
> Part 2 (models) and part 3 (similar-decision search and dashboard) follow.

![Uphold rate by month](outputs/figures/uphold_rate_by_month.png)

## First findings (part 1)

* **10,802 decisions** from a population of 90,378 banking, credit and mortgage decisions (January 2022 to September 2026).
  The monthly sample tracks the population's uphold rate within sampling error.
* **Uphold rates have fallen sharply:** about 35% of decisions in 2022-2024, but about 21% from July 2025, and the fall
  happens within every product. A model trained on earlier years has to be recalibrated.
* **Leakage is the main trap.** The same TF-IDF model scores 0.98 AUC on the full decision and 0.88 on the complaint
  and facts left unfiltered, but 0.66 on the leakage-safe input. About 0.08 AUC of that gap came from sentences that
  carry the investigator's view without naming them ("They thought the bank should refund...").
* Complaints brought through a representative are upheld less often (27% against 32%). Decisions that followed a
  provisional decision are upheld twice as often (55%), which is why that flag is not used as an input.

Details: [data notebook](notebooks/01_data_and_leakage.ipynb) and [data card](docs/data_card.md).

## Data

* **Source:** [Financial Ombudsman Service decisions database](https://www.financial-ombudsman.org.uk/businesses/resolving-complaint/ombudsman-decisions).
  Decisions are anonymised by the Ombudsman before publication.
* **Scope:** banking, credit and mortgages, January 2022 to September 2026.
* **Sample:** a stratified random sample of 200 decisions a month (random result pages within each month), plus
  the total and upheld counts for every month, so the sample can be checked against the population.
* **Split by date:** train 2022-2024 (6,754), validation H1 2025 (1,148), test July 2025 to September 2026 (2,900).

## Avoiding leakage

A decision document contains its own answer. The model input is built only from the **complaint** and **what
happened** sections. "What happened" is cut where the case history at the Ombudsman starts (the investigator's view,
who disagreed, any provisional decision), and any remaining sentence that reveals the outcome or an opinion is removed. The ombudsman's reasoning and final
decision are never used as input. They are used only to check the published outcome labels.

## Repository

```
src/fos_complaints/   collect (listing + PDF text), parse (sections, leakage filter), dataset (modelling table)
scripts/              collect.py entry point, notebook builder
notebooks/            01 data, representativeness, drift and the leakage check
docs/                 data card
outputs/              tables (population counts, data quality, leakage check) and figures
tests/                unit tests on synthetic decisions and a saved listing page
```

## Reproduce

```bash
pip install -r requirements.txt
python scripts/collect.py --start 2022-01 --end 2026-09 --per-month 200   # ~11,000 decisions, about an hour
PYTHONPATH=src python -m fos_complaints.dataset                            # parse and build the table
pytest -q
```
