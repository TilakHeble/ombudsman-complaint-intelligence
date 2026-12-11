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

**[Live dashboard](https://ombudsman-complaint-intelligence.streamlit.app/)** ·
[executive summary](docs/executive_summary.md) · [data card](docs/data_card.md) · [model card](docs/model_card.md)

![Uphold rate by month](outputs/figures/uphold_rate_by_month.png)

## Data findings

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

## Models

Trained on 2022-2024, settings chosen on January-June 2025, scored once on July 2025 to September 2026 (2,900
decisions, 21.4% upheld). Test figures are after the drift correction described below.

| Model | Valid AUC | Test AUC | Upheld in top 10% |
|---|---|---|---|
| Base rate | 0.50 | 0.52 | 25% |
| Intake facts: product, firm, complaint theme, representative, vulnerability cues | 0.58 | 0.60 | 33% |
| MiniLM-L6 frozen embeddings + logistic (best of three long-text strategies) | 0.59 | 0.58 | 35% |
| MiniLM-L6 fine-tuned (CPU, 3 epochs) | 0.59 | 0.62 | 39% |
| Ensemble: TF-IDF + fine-tuned MiniLM | 0.63 | 0.64 | 41% |
| **TF-IDF + logistic regression** | **0.66** | **0.64** | **42%** |

![Benchmark](outputs/figures/benchmark.png)

* **TF-IDF beats the transformer.** Fine-tuning improves on frozen embeddings, but the signal at intake is weak and
  largely lexical (which lender, which kind of complaint), and 6,800 labels and a small CPU-trained encoder are not
  enough to overtake a well-tuned linear model. Where both models put a complaint in their top 20%, 45% are upheld.
* **Recalibrating for drift without new labels.** The raw model expects the 2022-2024 uphold rate and predicts 32% on
  average against 21% observed. Platt scaling on H1 2025 barely helps because the rate kept falling. A **prior-shift
  correction** that swaps in the Ombudsman's own published uphold rate for the previous three months keeps the ranking
  and brings the mean prediction to 21.6% (Brier score 0.176 to 0.161).
* **The fall in uphold rates is within each complaint type, not a change of mix** (notebook 03): at 2022-2024 rates
  the 2025-26 mix would still give 35%. The sharpest falls are irresponsible lending (45% to 19%), Section 75 and
  chargeback (28% to 11%) and scams (33% to 19%).

Details: [models notebook](notebooks/02_models_and_calibration.ipynb) and
[root causes and vulnerability](notebooks/03_root_causes_and_vulnerability.ipynb).

## Similar past decisions

Each test complaint searches the 7,902 earlier decisions with four methods. Without human relevance labels, they are
scored on proxies a case handler cares about:

| Method | Same theme in top 10 | Same product | Same firm | Outcome of 25 nearest predicts this one (AUC) |
|---|---|---|---|---|
| random | 11% | 47% | 3% | 0.50 |
| TF-IDF | 66% | 93% | 50% | 0.63 |
| BM25 | 70% | 90% | 27% | 0.64 |
| MiniLM embeddings | 60% | 90% | 58% | 0.62 |
| **Hybrid (TF-IDF + MiniLM, reciprocal-rank fusion)** | **66%** | **93%** | **63%** | **0.64** |

* The share upheld among the nearest past decisions is **as predictive as the classifier** (0.64 AUC), and a case
  handler can read every one of them.
* The embeddings match the same firm far more often than word-based search; BM25 is best on the root-cause theme.
  The hybrid combines both and is what the dashboard uses.

Details: [similar decisions notebook](notebooks/04_similar_decisions.ipynb).

## Dashboard

**Live: [ombudsman-complaint-intelligence.streamlit.app](https://ombudsman-complaint-intelligence.streamlit.app/)**
(or locally: `streamlit run app/streamlit_app.py`)

* **Score a complaint:** paste a complaint (or pick a real 2025-26 one) to get the recalibrated chance of it being
  upheld, its root-cause theme, vulnerability cues, the words driving the score, and the most similar earlier
  decisions with the opening of the ombudsman's reasoning and a link to the full decision.
* **Explore past decisions:** filter by theme, product, firm, outcome or keyword, and see each decision's nearest
  precedents.
* **Trends and root causes** and **model performance**, including the leakage check and the search evaluation.

The app loads precomputed tables and a small TF-IDF model, with no transformer at runtime, so it runs on a free server.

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
src/fos_complaints/   collect (listing + PDF text), parse (sections, leakage filter), dataset (modelling table),
                      themes (root causes, vulnerability), modeling (metrics, drift recalibration),
                      experiments (baselines, benchmark), transformer (MiniLM embeddings and fine-tuning),
                      search (similar-decision search, evaluation, dashboard data)
app/                  Streamlit dashboard and its data (decision excerpts, precomputed neighbours)
scripts/              collect.py entry point, notebook builder
notebooks/            01 data and the leakage check, 02 models and calibration, 03 root causes and vulnerability,
                      04 similar past decisions
docs/                 executive summary, data card, model card
outputs/              tables (population counts, data quality, leakage check) and figures
tests/                unit tests on synthetic decisions and a saved listing page
```

## Reproduce

```bash
pip install -r requirements.txt
python scripts/collect.py --start 2022-01 --end 2026-09 --per-month 200   # ~11,000 decisions, about an hour
PYTHONPATH=src python -m fos_complaints.dataset                            # parse and build the table
PYTHONPATH=src python -m fos_complaints.experiments                        # baselines and benchmark

# transformer: pip install -r requirements-transformer.txt, then download the encoder
python -c "from huggingface_hub import snapshot_download as d; d('sentence-transformers/all-MiniLM-L6-v2', local_dir='models/all-MiniLM-L6-v2')"
PYTHONPATH=src python -m fos_complaints.transformer embed    --model models/all-MiniLM-L6-v2
PYTHONPATH=src python -m fos_complaints.transformer finetune --model models/all-MiniLM-L6-v2 --epochs 3   # ~1 h on CPU
PYTHONPATH=src python -m fos_complaints.search                             # search evaluation and dashboard data
python scripts/build_notebooks.py                                          # execute all notebooks
streamlit run app/streamlit_app.py
pytest -q
```
