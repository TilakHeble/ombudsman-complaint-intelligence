# Will the Ombudsman uphold this complaint?

*Executive summary. [Live dashboard](https://ombudsman-complaint-intelligence.streamlit.app/). Details in the
[data card](data_card.md), [model card](model_card.md) and the four notebooks.*

## The question

When a customer is unhappy with how a bank, lender or card provider handled a complaint, they can take it to the
**Financial Ombudsman Service**. Its decisions cost firms money and reputation, and the FCA's Consumer Duty expects
firms to learn from them. A complaints team receiving a new complaint would like to know: **how likely is the
Ombudsman to rule against us, what is the complaint really about, is the customer vulnerable, and how were similar
complaints decided?** The Ombudsman publishes every final decision, so the evidence exists. Can it be turned into
that tool?

## How it was tested

* **Data:** 11,371 final decisions on banking, credit and mortgages, January 2022 to September 2026: a random sample
  of 200 a month from the 90,378 published, plus the monthly totals so the sample could be checked (it tracks the
  population within sampling error). After quality checks, 10,802 decisions.
* **No peeking at the answer.** A decision contains its own outcome. Models see only the customer's complaint and the
  facts, with the case history at the Ombudsman removed (the investigator's view, provisional decisions). A model
  given the whole decision scores 0.98 AUC, which is meaningless; the leakage-safe input is the honest test.
* **Validation through time:** train on 2022-2024, tune on January-June 2025, score once on July 2025 to
  September 2026 (2,900 decisions).
* **Models:** intake facts only; TF-IDF text features with logistic regression; MiniLM transformer embeddings; a
  fine-tuned MiniLM transformer; an ensemble. Plus a similar-decision search (TF-IDF, BM25, MiniLM, hybrid).

## The answer

| Model (scored on July 2025 to September 2026) | ROC AUC | Upheld among the 10% flagged |
|---|---|---|
| Current uphold rate (no model) | 0.52 | 25% |
| Intake facts (product, firm, theme, representative, vulnerability) | 0.60 | 33% |
| MiniLM transformer, fine-tuned | 0.62 | 39% |
| **TF-IDF + logistic regression (champion)** | **0.64** | **42%** |
| Outcome of the 25 most similar past decisions | 0.64 | |

The test-period uphold rate was 21%; the model's top 10% were upheld twice as often.

**Six findings:**

1. **The Ombudsman is upholding far fewer banking complaints.** About 35% were upheld in 2022-2024 and 21% from
   July 2025. The fall is **within** every kind of complaint, not a change of mix: at 2022-2024 rates, the 2025-26 mix
   would still give 35%. The sharpest falls: irresponsible lending (45% to 19%), Section 75 and chargeback (28% to 11%)
   and scams (33% to 19%).
2. **Scams are now the biggest single issue,** up from about one decision in seven to about a quarter.
3. **The outcome is only partly predictable at intake.** The best model reaches 0.64 AUC. Much of what decides a case
   (the evidence, the calls, what the firm knew) is not in the complaint text.
4. **A simple text model beats the transformer.** The signal is largely which lender and which kind of complaint, which
   TF-IDF captures directly; 6,800 labelled cases and a small CPU-trained transformer are not enough to overtake it.
5. **Similar past decisions are as predictive as the model** and far easier to explain: the share upheld among the 25
   nearest earlier decisions gives the same AUC (0.64), and 9 in 10 of the top matches are the same product.
6. **Leakage hides in plain sentences.** Removing only sentences that named the investigator still left 0.08 AUC of
   leakage ("They thought the bank should refund..."). Cutting the case history entirely was necessary.

## How much to trust it

* **Raw probabilities are too high after drift** (32% predicted against 21% observed). A **prior-shift correction** that
  uses the Ombudsman's own published uphold rate for the previous three months fixes this without new labels
  (mean prediction 21.6%, Brier 0.176 to 0.161).
* **Stable over time:** test AUC by quarter ranges 0.61-0.67.
* **Labels are clean:** the published outcome agrees with the decision's own wording in 99% of cases.
* **These are disputed cases only.** Published final decisions are complaints that reached an ombudsman, not every
  complaint a firm receives; most are resolved earlier.
* **Themes and vulnerability cues are keyword rules.** They are good for triage and trends, not for decisions about
  individual customers.

## Recommendations

1. **Complaints teams:** use the score to prioritise review of complaints most likely to be upheld, and read the
   similar past decisions before responding; the precedent is more persuasive to a case handler than a number.
2. **Consumer Duty and risk:** monitor uphold rates by root cause each quarter against the Ombudsman's published
   totals; the 2025-26 fall shows how fast the benchmark moves.
3. **Vulnerability:** route complaints with vulnerability cues to a human reviewer; never use the cue as a model
   penalty.
4. **Operating the model:** recalibrate monthly with the prior-shift correction, refit yearly, and re-check leakage
   whenever the input text changes.

*Data: Financial Ombudsman Service published final decisions (anonymised by the Ombudsman), 2022-2026.*
