"""Build and execute the analysis notebooks in notebooks/.

    python scripts/build_notebooks.py            # all
    python scripts/build_notebooks.py 01         # selected
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nbtools import code, md, write_and_run  # noqa: E402

NB = Path(__file__).resolve().parents[1] / "notebooks"

SETUP = code("""
import sys, warnings
from pathlib import Path
ROOT = Path.cwd().parent
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
pd.set_option("display.width", 160); pd.set_option("display.max_columns", 30)
plt.rcParams.update({"figure.figsize": (9, 4), "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3})
T = ROOT / "outputs" / "tables"; FIG = ROOT / "outputs" / "figures"; PROC = ROOT / "data" / "processed"
df = pd.read_parquet(PROC / "decisions.parquet")
pop = pd.read_csv(T / "population_by_month.csv")
print(f"{len(df):,} decisions in the modelling table; {pop.total.sum():,} in the population")
""")

# ----------------------------------------------------------------------------- 01
N01 = [
    md("""
# 01. Data: Financial Ombudsman decisions on banking, credit and mortgages, 2022-2026

**Question for the project:** when a customer complains about a bank or lender, how likely is the Financial
Ombudsman to rule in the customer's favour, and what is the complaint about?
Who would use the answer: complaints and Consumer Duty teams in banks, lenders and card providers, which must
handle complaints fairly and spot systemic problems early.

**Source:** the Ombudsman's [decisions database](https://www.financial-ombudsman.org.uk/businesses/resolving-complaint/ombudsman-decisions).
Every final decision is published as an anonymised PDF, listed with its date, business, product tag and outcome
(upheld / not upheld).

**Sample:** sector "Banking, credit and mortgages", January 2022 to September 2026. For each month we drew
200 decisions from random result pages, and recorded the month's total and upheld counts so the sample can be
checked against the population (`src/fos_complaints/collect.py`).
"""),
    SETUP,
    md("## 1. From PDFs to a modelling table"),
    code("""
q = pd.read_csv(T / "data_quality.csv")
q
"""),
    md("""
About 1% of decisions lose the **complaint** or **what happened** heading in PDF extraction, and another 4% have fewer
than 40 words of usable input once the case history and outcome-revealing sentences are removed (typically short
decisions that only refer back to an investigator's view or a provisional decision).

**Label check.** The outcome label comes from the listing. The parser also reads the decision's own last section
("I uphold / I don't uphold this complaint"). Where it can read it, the two agree in about 99% of cases. Most of the
rest are partly upheld decisions listed as "Not upheld" or the other way round: a small, genuine amount of label
noise that the models have to live with.
"""),
    md("## 2. Is the sample representative?"),
    code("""
s = df.groupby("month").agg(sample=("upheld", "mean"), n=("drn", "size"))
p = pop.assign(population=pop.upheld / pop.total).set_index("month")
cmp_ = p[["total", "population"]].join(s)
fig, ax = plt.subplots(1, 2, figsize=(13, 4), gridspec_kw={"width_ratios": [2, 1]})
x = pd.to_datetime(cmp_.index)
ax[0].plot(x, cmp_.population, label="population (all decisions)", lw=2)
ax[0].plot(x, cmp_["sample"], label="sample (about 190 a month)", lw=1, alpha=0.8)
for name, a, b, c in [("train", "2022-01", "2024-12", "C0"), ("valid", "2025-01", "2025-06", "C1"),
                      ("test", "2025-07", "2026-09", "C2")]:
    ax[0].axvspan(pd.Timestamp(a), pd.Timestamp(b) + pd.offsets.MonthEnd(), alpha=0.06, color=c)
    ax[0].text(pd.Timestamp(a), 0.52, name, fontsize=9)
ax[0].set_ylim(0.1, 0.55); ax[0].set_ylabel("share upheld"); ax[0].legend(loc="lower left")
ax[0].set_title("Uphold rate by month")
ax[1].bar(x, cmp_.total, width=25); ax[1].set_title("Decisions published per month (population)")
plt.tight_layout(); plt.savefig(FIG / "uphold_rate_by_month.png", dpi=120); plt.show()
err = (cmp_["sample"] - cmp_.population)
print(f"sample minus population, by month: mean {err.mean():+.3f}, sd {err.std():.3f} "
      f"(binomial sd at n=190, p=0.3 is {np.sqrt(0.3 * 0.7 / 190):.3f})")
"""),
    md("""
The sample tracks the population month by month, with differences about the size expected from sampling alone.

**The headline finding is the drift.** About a third of banking complaints decided in 2022-2023 were upheld,
but only about a fifth by 2026. This matters for the models: a model trained on 2022-2024 and tested on 2025-2026
will over-predict upholds unless it is recalibrated. That is why the split is by date, not random, and why
calibration is reported in part 2.
"""),
    code("""
yr = df.assign(year=df.date.dt.year)
mix = pd.crosstab(yr.year, yr["product"], normalize="index").round(3)
rate = yr.pivot_table(index="year", columns="product", values="upheld", aggfunc="mean").round(3)
display(mix.drop(columns=[c for c in mix if mix[c].max() < 0.01]))
display(rate.drop(columns=[c for c in rate if c not in mix or mix[c].max() < 0.01]))
"""),
    md("""
The fall in uphold rates happens within each product, not only through a change in the mix of complaints.
"""),
    md("## 3. Who complains, and about whom"),
    code("""
def rates(col, min_n=100):
    g = df.groupby(col).upheld.agg(["size", "mean"]).rename(columns={"size": "decisions", "mean": "upheld"})
    return g[g.decisions >= min_n].sort_values("decisions", ascending=False).round(3)

display(rates("complainant"))
display(rates("represented"))
display(rates("has_provisional"))
"""),
    md("""
* **Represented complaints** (by a claims management company, a solicitor or another representative) are upheld
  *less* often than complaints brought by customers themselves, about 27% against 32%.
* **Decisions that followed a provisional decision** are upheld about twice as often (55% against 25%). An
  ombudsman usually issues a provisional decision when they intend to reach a different outcome from the investigator,
  most often in the customer's favour. Whether a provisional decision exists is only known late in the process, so it
  is *not* used as a model input; the provisional findings are also cut from the text (section 5).
"""),
    code("""
firms = rates("firm", min_n=120)
ax = firms.upheld.sort_values().plot.barh(figsize=(8, 6))
ax.axvline(df.upheld.mean(), color="k", ls="--", lw=1, label="all firms")
ax.set_xlabel("share of decisions upheld, 2022-2026 sample"); ax.legend()
plt.title("Firms with at least 120 decisions in the sample"); plt.tight_layout()
plt.savefig(FIG / "uphold_by_firm.png", dpi=120); plt.show()
firms
"""),
    md("""
Uphold rates vary a lot between firms. Raw rates are not a fair league table: firms differ in product mix,
customer base and when their complaints were decided. The firm name is kept as a candidate feature, and in part 2 we
compare models with and without it, because a complaints team scores its own firm's complaints.
"""),
    md("## 4. The text"),
    code("""
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
ax[0].hist(df.n_words.clip(upper=1500), bins=60)
ax[0].set_title("Words of model input per decision (clipped at 1,500)"); ax[0].set_xlabel("words")
ax[1].hist(df.n_sent_dropped.clip(upper=15), bins=16)
ax[1].set_title("Outcome-revealing sentences removed per decision"); ax[1].set_xlabel("sentences")
plt.tight_layout(); plt.savefig(FIG / "text_lengths.png", dpi=120); plt.show()
print(df[["n_words", "n_sent_kept", "n_sent_dropped"]].describe(percentiles=[.5, .9, .99]).round(0))
print(f"share of inputs over 512 words: {(df.n_words > 512).mean():.0%}")
"""),
    md("""
The median input is about 310 words, and about one in five exceeds 512 words. That is the usual limit of a BERT-style
model (512 *tokens*, which is fewer words), so part 2 compares truncation with a head-and-tail window.
"""),
    code("""
ex = df[(df.n_sent_dropped >= 2) & (df.n_words.between(120, 200))].iloc[0]
print(ex.drn, ex.firm, "|", ex.outcome)
print("\\nMODEL INPUT:\\n", ex.model_text)
print("\\nNEVER USED AS INPUT (start of the ombudsman's reasoning):\\n", ex.findings[:500], "...")
"""),
    md("## 5. Why the leakage filter matters"),
    md("""
A decision contains its own answer, so a careless text model is easy to make look brilliant. To show the size of the
problem, the same simple model (TF-IDF + logistic regression, trained on 2022-2024, scored on the first half of 2025)
is fitted on three inputs:

1. **the full decision** (complaint, facts, reasoning and final decision);
2. **complaint and facts without the filter** (these still contain the investigator's view and provisional findings);
3. **the leakage-safe input** used in this project.
"""),
    code("""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline

tr, va = df[df.split == "train"], df[df.split == "valid"]
inputs = {
    "full decision": lambda d: d.complaint + " " + d.background + " " + d.findings + " " + d.final,
    "complaint + facts, unfiltered": lambda d: d.complaint + " " + d.background,
    "leakage-safe input": lambda d: d.model_text,
}
res = []
for name, f in inputs.items():
    m = make_pipeline(TfidfVectorizer(min_df=5, max_features=50000, ngram_range=(1, 2), sublinear_tf=True),
                      LogisticRegression(C=2, max_iter=2000))
    m.fit(f(tr), tr.upheld)
    res.append({"input": name, "valid ROC AUC": roc_auc_score(va.upheld, m.predict_proba(f(va))[:, 1])})
    if name == "complaint + facts, unfiltered":
        vec, lr = m.named_steps.values()
        top = pd.Series(lr.coef_[0], vec.get_feature_names_out()).sort_values()
leak = pd.DataFrame(res).round(3)
leak.to_csv(T / "leakage_check.csv", index=False)
leak
"""),
    code("""
print("Strongest 'not upheld' terms without the filter:", ", ".join(top.index[:12]))
print("Strongest 'upheld' terms without the filter:    ", ", ".join(top.index[-12:][::-1]))
"""),
    md("""
The full decision is almost perfectly predictable, which is meaningless. Without the filter, the complaint and facts
still give away much of the answer through the investigator's view ("our investigator didn't uphold", "disagreed with
our investigator").

**Leakage hides in sentences that never name it.** A first version of the filter removed only sentences that
mentioned the investigator, and scored about 0.74. Reading its inputs showed follow-on sentences such as "They thought
the bank should refund the money" and "The bank disagreed", which carry the investigator's view without naming them.
The final filter cuts "what happened" at the start of the case history, and the score fell to the figure above. That
drop of about 0.08 AUC was leakage, not signal.

The leakage-safe input is much harder, and that difficulty is the honest starting point for part 2.

**Next (part 2):** baselines and a fine-tuned transformer on the leakage-safe input, with temporal validation and
recalibration for the falling uphold rate.
"""),
]

BOOKS = {"01": ("01_data_and_leakage.ipynb", N01)}

if __name__ == "__main__":
    which = sys.argv[1:] or list(BOOKS)
    for k in which:
        name, cells = BOOKS[k]
        write_and_run(cells, NB / name)
