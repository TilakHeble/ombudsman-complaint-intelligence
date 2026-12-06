# Data card: Financial Ombudsman decisions, banking, credit and mortgages, 2022-2026

## Source and licence

* **Publisher:** Financial Ombudsman Service, [decisions database](https://www.financial-ombudsman.org.uk/businesses/resolving-complaint/ombudsman-decisions).
  All final decisions since April 2013 are published as PDFs. The Ombudsman anonymises them before publication
  (customers appear as "Mr A", "Mrs B", small businesses as "B Ltd").
* **Access:** public web pages and PDFs. robots.txt does not disallow the decisions or the search pages.
  Collection is rate-limited (4 requests a second) and identifies the project in its user agent.
* **Not included in this repository:** the decision text itself (`data/raw/`, `data/processed/`). Run
  `scripts/collect.py` and `python -m fos_complaints.dataset` to rebuild it.

## Sampling

| | |
|---|---|
| Sector | Banking, credit and mortgages (listing tags: Banking and Payments, Consumer Credit, Mortgages) |
| Period | decisions dated 1 January 2022 to 30 September 2026 (57 months) |
| Population | 90,378 decisions, 30.1% upheld |
| Sample | 200 a month from random result pages within each month (seed 7): 11,371 decisions |
| Population counts | total and upheld decisions for every month, `outputs/tables/population_by_month.csv` |

The monthly uphold rate of the sample differs from the population by 0.029 (standard deviation), slightly less than
binomial sampling error alone, so the sample is representative month by month.

## Processing

1. PDF text extracted with pypdf; page headers (decision reference, page numbers) removed; quotes and dashes
   normalised; hyphenated line breaks joined.
2. The text is split on the decision template's headings: *The complaint*, *What happened*, *What I've decided -
   and why*, *My final decision*, plus provisional-decision headings where present.
3. **Model input** = *The complaint* + *What happened*, with the case history removed (`parse.clean_input`):
   "What happened" is cut at the first sentence mentioning the investigator, an adjudicator, a provisional decision,
   the ombudsman or the referral to the service. Any remaining sentence matching outcome or opinion patterns
   ("uphold", "I think", "should refund") is dropped.
4. Quality filters (`outputs/tables/data_quality.csv`):

| Step | Decisions |
|---|---|
| collected | 11,371 |
| PDF text extracted | 11,371 |
| complaint and what-happened sections found | 11,246 |
| model input at least 40 words | 10,802 |

## Labels

* **upheld** (1/0): the outcome shown on the listing. Partly upheld decisions are listed as either "Upheld" or
  "Not upheld" by the Ombudsman; the listing value is used as published.
* **Check:** the parser reads the outcome from the decision's own final section for 9,869 decisions; 98.9% agree
  with the listing. The disagreements are mostly partly-upheld decisions, so about 1% label noise remains.

## Splits (by decision date)

| Split | Dates | Decisions | Upheld |
|---|---|---|---|
| train | Jan 2022 - Dec 2024 | 6,754 | 35.2% |
| valid | Jan 2025 - Jun 2025 | 1,148 | 31.0% |
| test | Jul 2025 - Sep 2026 | 2,900 | 21.4% |

## Fields (`data/processed/decisions.parquet`)

`drn` reference · `date`, `month`, `split` · `firm` (unified spelling) and `business` (as listed) · `product` tag ·
`outcome`, `upheld` · `complainant` (Mr / Mrs-Ms-Miss / joint / business) · `represented` (by a claims company,
solicitor or other representative) · `has_provisional` · `n_words`, `n_sent_kept`, `n_sent_dropped` ·
`model_text` (leakage-safe input) · `complaint`, `background`, `findings`, `final` (sections; `findings` and `final`
are never model inputs) · `text_outcome` (outcome read from the text) · `snippet` (listing preview).

## Known limitations

* **Drift.** The uphold rate fell from about 35% (2022-2024) to about 21% (H2 2025-2026), within every product.
  Models trained on earlier years need recalibration.
* **Selection.** Published final decisions are complaints that reached an ombudsman. Most complaints are settled by
  the firm or at the investigator stage, so these are the harder, disputed cases, not all complaints a bank receives.
* **Leakage risk.** The filter is rule-based. A TF-IDF model on the full decision scores 0.98 AUC, on unfiltered
  complaint and facts 0.88, and on the leakage-safe input 0.66 (`outputs/tables/leakage_check.csv`). The facts
  section can still contain the firm's own response, which is legitimate information at complaint time.
* **Representation, provisional decisions and firm names** are recorded for analysis. Whether a provisional decision
  exists is known only late in the process, so it is not a model input.
