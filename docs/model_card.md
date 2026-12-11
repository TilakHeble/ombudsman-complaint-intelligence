# Model card: complaint uphold score (TF-IDF + logistic regression)

| | |
|---|---|
| **Purpose** | Rank incoming banking, credit and mortgage complaints by how likely the Financial Ombudsman is to uphold them, to prioritise human review |
| **Not for** | Deciding a complaint, refusing redress, or any decision about an individual customer without human review |
| **Input** | The customer's complaint and the facts (text), without the investigator's view, provisional decisions or the ombudsman's reasoning |
| **Output** | Probability of "upheld", recalibrated monthly to the Ombudsman's published uphold rate for the previous three months |
| **Model** | TF-IDF of words and bigrams (min_df 5, up to 80,000 features, sublinear tf) and L2 logistic regression (C = 3, chosen on H1 2025) |
| **Artefact** | `outputs/models/tfidf_app.joblib` (scikit-learn 1.9.1), refitted with the same settings; test ROC AUC 0.639 |
| **Training data** | 6,754 final decisions dated 2022-2024 (35.2% upheld); see the [data card](data_card.md) |

## Performance

Test period: July 2025 to September 2026, 2,900 decisions, 21.4% upheld. Never used for training or tuning.

| Metric | Value |
|---|---|
| ROC AUC | 0.642 (validation H1 2025: 0.656) |
| PR AUC | 0.353 (base rate 0.214) |
| Upheld among the top 10% | 42% |
| Brier score, raw / after prior-shift recalibration | 0.176 / 0.161 |
| Mean prediction, raw / recalibrated | 32.2% / 21.6% |
| ROC AUC by quarter | 0.61, 0.64, 0.67, 0.66, 0.64 |

Alternatives tested on the same split: intake facts only (0.60), MiniLM frozen embeddings (0.58-0.59), fine-tuned
MiniLM-L6 (0.62), TF-IDF + facts (0.63), ensemble of TF-IDF and fine-tuned MiniLM (0.64). TF-IDF was chosen as the
simplest model with the best validation score.

## What drives the score

Firm and lender names and complaint types dominate the strongest terms (for example "irresponsibly lent" and "the car"
towards upheld; "scam" and "timeshare" towards not upheld). The dashboard shows the words pushing each score up and
down.

## Risks and limitations

* **Drift.** The uphold rate fell by 14 points in two years within every complaint type. Without recalibration the
  model over-predicts; recalibrate monthly and refit yearly.
* **Leakage.** The input filter is rule-based. If the input source changes (for example to a firm's own complaint
  notes), re-run the leakage check in notebook 01.
* **Population.** Trained on disputed cases that reached an ombudsman. Scores on complaints at first contact with the
  firm will be shifted.
* **Firm effects.** Lender names carry signal. For use within one firm, refit on that firm's own decisions or compare
  within firm.
* **Fairness.** Vulnerability cues are not model inputs to the text model, but text can describe vulnerability. Uphold
  rates for complaints with vulnerability cues are reported in notebook 03; monitor score distributions by cue.
