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


# ----------------------------------------------------------------------------- 02
N02 = [
    md("""
# 02. Models: predicting the outcome from the complaint text

**Task.** From what is known when a complaint arrives (the customer's complaint and the facts, leakage-safe, plus
the product, firm and who is complaining), predict whether the Ombudsman will uphold it.

**Design.** Train on 2022-2024, choose settings on January-June 2025, score once on July 2025 to September 2026.
Every model is compared on the same test period, before and after recalibration for the falling uphold rate.

| Model | What it sees |
|---|---|
| base rate | nothing (the 2022-2024 uphold rate) |
| intake facts | product, complainant type, firm, root-cause theme, representative, vulnerability cues, length |
| TF-IDF | words and two-word phrases of the complaint text, logistic regression |
| TF-IDF + facts | both |
| MiniLM embeddings | frozen sentence-transformer vectors of the text, logistic regression |
| MiniLM fine-tuned | the transformer trained end to end on uphold / not upheld |
| ensemble | average of the TF-IDF and fine-tuned transformer logits (nothing fitted) |

The transformer is `all-MiniLM-L6-v2` (22M parameters), small enough to fine-tune on a laptop CPU. Inputs are cut to
256 tokens; for the frozen embeddings three ways of handling longer complaints are compared (first 256 tokens, first
128 + last 126 tokens, and the average over all 256-token chunks).
"""),
    SETUP,
    code("""
from fos_complaints import modeling as M
from fos_complaints.experiments import benchmark
NAMES = {"ensemble_tfidf_ft": "Ensemble: TF-IDF + fine-tuned MiniLM", "base_rate": "Base rate", "intake_facts": "Intake facts (logistic)", "tfidf": "TF-IDF (logistic)",
         "tfidf_facts": "TF-IDF + facts (logistic)"}
def nice(m):
    if m in NAMES: return NAMES[m]
    if m.startswith("emb_"):
        mode = {"head": "first 256 tokens", "tail": "head + tail", "chunks": "all chunks"}[m.rsplit("_", 1)[1]]
        return "MiniLM-" + m.split("MiniLM-")[1].split("-")[0] + " frozen embeddings (" + mode + ")"
    if m.startswith("ft_"): return "MiniLM-" + m.split("MiniLM-")[1].split("-")[0] + " fine-tuned"
    return m
b = benchmark()
b["model"] = b.model.map(nice)
preds = pd.read_parquet(T / "predictions.parquet")
"""),
    md("## 1. Benchmark"),
    code("""
cols = ["roc_auc", "pr_auc", "upheld_top10", "brier", "mean_pred"]
val = b[(b.split == "valid")].set_index("model")[["roc_auc"]].rename(columns={"roc_auc": "valid AUC"})
tst = b[(b.split == "test") & (b.calibration == "prior shift (last 3 months)")].set_index("model")[cols]
tst.columns = ["test AUC", "test PR AUC", "upheld in top 10%", "Brier", "mean prediction"]
bench = val.join(tst).sort_values("valid AUC")
bench.round(3).to_csv(T / "benchmark_summary.csv")
print(f"test uphold rate {preds[preds.split == 'test'].upheld.mean():.1%}")
bench.style.format("{:.3f}")
"""),
    code("""
ax = bench[["valid AUC", "test AUC"]].plot.barh(figsize=(9, 0.45 * len(bench) + 1.5))
ax.set_xlim(0.45, max(0.75, bench["valid AUC"].max() + 0.03)); ax.axvline(0.5, color="k", lw=0.8)
ax.set_xlabel("ROC AUC"); plt.title("Same models, H1 2025 (valid) and Jul 2025-Sep 2026 (test)")
plt.tight_layout(); plt.savefig(FIG / "benchmark.png", dpi=120); plt.show()
"""),
    md("## 2. Recalibration for a falling uphold rate"),
    code("""
best = bench["valid AUC"].idxmax()
col = {nice(c): c for c in preds.columns}[best]
print("best model on validation:", best)
cal = b[(b.model == best) & (b.split == "test")].set_index("calibration")[["roc_auc", "brier", "log_loss", "mean_pred"]]
cal.round(4)
"""),
    code("""
te = preds[preds.split == "test"]; va = preds[preds.split == "valid"]
pop = pd.read_csv(T / "population_by_month.csv")
base_tr = preds[preds.split == "train"].upheld.mean()
versions = {"raw": te[col], "Platt (fitted on H1 2025)": M.platt(va[col], va.upheld)(te[col]),
            "prior shift (last 3 months)": M.prior_shift(te[col], base_tr, M.recent_rate(te.month, pop))}
fig, ax = plt.subplots(figsize=(6, 5.5))
for name, p in versions.items():
    c = M.calibration_table(te.upheld.values, np.asarray(p))
    ax.plot(c.predicted, c.observed, "o-", label=name)
ax.plot([0, 0.7], [0, 0.7], "k--", lw=0.8); ax.set_xlabel("predicted uphold probability (decile mean)")
ax.set_ylabel("observed uphold rate"); ax.legend(); ax.set_title(f"Calibration on the test period: {best}")
plt.tight_layout(); plt.savefig(FIG / "calibration.png", dpi=120); plt.show()
"""),
    md("""
The raw model expects the 2022-2024 uphold rate (35%), but the test period runs at 21%, so every decile is
over-predicted. Platt scaling fitted on H1 2025 corrects only part of this, because the rate kept falling after
June 2025. The **prior-shift correction** keeps the model's ranking and replaces the training uphold rate with the
Ombudsman's own published rate for the previous three months, which a firm would know at the time. It needs no new
labels from the firm and brings the predictions in line with what happened.
"""),
    md("## 3. Does the ranking hold month by month?"),
    code("""
keep = [c for c in ["tfidf", "intake_facts", "ft_all-MiniLM-L6-v2", "ensemble_tfidf_ft"] if c in preds]
keep = list(dict.fromkeys([col] + keep))
from sklearn.metrics import roc_auc_score
q = te.assign(q=pd.PeriodIndex(te.month, freq="M").asfreq("Q").astype(str))
mon = q.groupby("q").apply(lambda g: pd.Series({nice(c): roc_auc_score(g.upheld, g[c]) for c in keep} |
                                               {"decisions": len(g), "upheld": g.upheld.mean()}))
mon.round(3)
"""),
    md("## 4. Who gets flagged"),
    code("""
p = versions["prior shift (last 3 months)"]
dec = pd.qcut(pd.Series(np.asarray(p)).rank(method="first"), 10, labels=range(1, 11))
lift = te.assign(decile=dec.values).groupby("decile", observed=True).upheld.agg(["mean", "size"])
ax = lift["mean"].plot.bar(figsize=(8, 3.5), color="C0")
ax.axhline(te.upheld.mean(), color="k", ls="--", lw=1, label="test uphold rate")
ax.set_xlabel("score decile (10 = most likely to be upheld)"); ax.set_ylabel("share upheld"); ax.legend()
plt.title(best); plt.tight_layout(); plt.savefig(FIG / "lift.png", dpi=120); plt.show()
lift.round(3).T
"""),
    md("## 5. What the TF-IDF model has learnt"),
    code("""
terms = pd.read_csv(T / "tfidf_terms.csv", index_col=0)["coef"]
print("Pointing to NOT upheld:", ", ".join(terms.nsmallest(30).index))
print()
print("Pointing to upheld:    ", ", ".join(terms.nlargest(30).index))
"""),
    md("""
Many strong terms are **firm and lender names**, on both sides, and **complaint types** ("irresponsibly lent", "the car" towards upheld; "scam", "timeshare" towards not
upheld). That is real signal at intake, but it also means a text model partly learns which firm and which product,
which the intake-facts model already knows.
"""),
    md("## 6. The transformer: what fine-tuning did, and why TF-IDF still wins"),
    code("""
h = pd.read_csv(T / "finetune_history_all-MiniLM-L6-v2.csv")
h.assign(minutes=(h.seconds / 60).round(0)).drop(columns="seconds").round(4)
"""),
    code("""
ft, tf = "ft_all-MiniLM-L6-v2", "tfidf"
print(f"rank correlation of TF-IDF and fine-tuned scores on the test period: "
      f"{te[[ft, tf]].rank().corr().iloc[0, 1]:.2f}")
both = te.assign(tf_top=te[tf].rank(pct=True) > 0.8, ft_top=te[ft].rank(pct=True) > 0.8)
pd.crosstab(both.tf_top, both.ft_top, values=both.upheld, aggfunc="mean").round(3).rename_axis(
    index="TF-IDF top 20%", columns="fine-tuned top 20%")
"""),
    md("""
**Result: the fine-tuned transformer does not beat TF-IDF here.** It improves on the frozen embeddings (validation
AUC about 0.59 against 0.57-0.59, test 0.62 against 0.58-0.59), but TF-IDF + logistic regression is better on both
periods (0.66 validation, 0.64 test), and averaging the two adds nothing.

Why, and what it means:

* **The signal is weak and lexical.** Much of what predicts the outcome at intake is *which* lender and *which* kind of
  complaint: names and phrases that TF-IDF picks up directly, including rare ones the transformer's 256-token window
  may cut off.
* **Training was small for a transformer:** about 6,800 labelled complaints, a 22M-parameter general-purpose sentence
  encoder, three epochs on a CPU (about 18 minutes an epoch). Training loss kept falling while validation AUC barely
  moved, so more epochs would mostly overfit.
* **The two models agree only moderately** (rank correlation 0.65). Where both put a complaint in their top 20%, 45% are
  upheld, against 29% for complaints only TF-IDF flags. Agreement is a useful confidence signal for a case handler,
  but averaging the two scores does not raise AUC.

Ways to close the gap, beyond this project's CPU budget: a domain model (legal or financial BERT), longer inputs, and
many more labels (about 90,000 banking decisions were published in this period alone). The honest conclusion for a
complaints team is that a **well-built TF-IDF model is the right production choice today**, with the transformer
kept for what it is good at: finding similar past decisions (part 3).
"""),
]


# ----------------------------------------------------------------------------- 03
N03 = [
    md("""
# 03. What are people complaining about, and has the Ombudsman changed?

A complaints team needs more than a score: it needs to know **what** complaints are about (root causes), **which
customers may be vulnerable** (the FCA's Consumer Duty requires firms to identify and support them), and **where
outcomes are moving**.

Themes and vulnerability cues come from transparent keyword rules (`src/fos_complaints/themes.py`), matched on the
complaint section first and then on the leakage-safe facts. They are descriptive labels, not model targets.
"""),
    SETUP,
    code("""
from fos_complaints import modeling as M
tr, va, te = M.load()
d = pd.concat([tr, va, te], ignore_index=True)
d["period"] = d.split.map({"train": "2022-24", "valid": "H1 2025", "test": "Jul 2025-Sep 2026"})
periods = ["2022-24", "H1 2025", "Jul 2025-Sep 2026"]
print(f"themed: {(d.theme != 'Other').mean():.1%} of decisions")
"""),
    md("## 1. Root causes"),
    code("""
share = pd.crosstab(d.theme, d.period, normalize="columns")[periods]
rate = d.pivot_table(index="theme", columns="period", values="upheld", aggfunc="mean")[periods]
tab = share.add_suffix(" share").join(rate.add_suffix(" upheld")).sort_values("2022-24 share", ascending=False)
tab.round(3).to_csv(T / "themes_by_period.csv")
tab.style.format("{:.0%}")
"""),
    code("""
order = tab.index[::-1]
fig, ax = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
y = np.arange(len(order))
for k, (pr, c) in enumerate(zip(periods, ["C0", "C1", "C2"])):
    ax[0].barh(y + (k - 1) * 0.27, share.loc[order, pr], height=0.27, color=c, label=pr)
    ax[1].barh(y + (k - 1) * 0.27, rate.loc[order, pr], height=0.27, color=c, label=pr)
ax[0].set_yticks(y, order); ax[0].set_title("Share of decisions"); ax[1].set_title("Share upheld")
ax[0].xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
ax[1].xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
ax[1].legend(loc="lower right"); plt.tight_layout(); plt.savefig(FIG / "themes.png", dpi=120); plt.show()
"""),
    md("""
* **Scams** grew from about one decision in seven in 2022-2024 to about a quarter from 2025, and are now the largest
  theme. The rules changed in this period too: mandatory reimbursement for most authorised push payment scams started
  in October 2024.
* **Irresponsible lending** is close behind; car finance and Section 75 / chargeback have both grown.
* **Uphold rates fell in almost every theme**, most sharply for irresponsible lending (45% to 19%), Section 75 and
  chargeback (28% to 11%) and scams (33% to 19%). Mortgages changed least (34% to 30%).
"""),
    md("## 2. Is the fall in uphold rates just a change in what people complain about?"),
    code("""
base = d[d.split == "train"].groupby("theme").upheld.mean()
rows = []
for pr in periods:
    g = d[d.period == pr]
    mix = g.theme.value_counts(normalize=True)
    rows.append({"period": pr, "actual upheld": g.upheld.mean(),
                 "expected from theme mix at 2022-24 rates": (mix * base.reindex(mix.index)).sum()})
mixcheck = pd.DataFrame(rows).set_index("period")
mixcheck.round(3).to_csv(T / "drift_mix_check.csv")
mixcheck.style.format("{:.1%}")
"""),
    md("""
**No.** If each theme had kept its 2022-2024 uphold rate, the change in theme mix alone would leave the overall rate
almost unchanged. The fall happens *within* themes: the Ombudsman is upholding fewer complaints of the same kind.
For a model this is **concept drift in the base rate**, which is why part 2 tests recalibration rather than
assuming yesterday's rate.
"""),
    md("## 3. Vulnerability"),
    code("""
v = d.assign(vul=d.vulnerability.str.split("; ")).explode("vul")
v = v[v.vul != ""]
vt = v.groupby("vul").upheld.agg(decisions="size", upheld="mean").sort_values("decisions", ascending=False)
print(f"decisions with at least one vulnerability cue: {d.vulnerable.mean():.1%}")
vt.loc["(no cue)"] = [int((~d.vulnerable).sum()), d.loc[~d.vulnerable, "upheld"].mean()]
vt.round(3).to_csv(T / "vulnerability.csv")
vt.style.format({"upheld": "{:.0%}"})
"""),
    md("""
About one complaint in seven mentions a vulnerability cue, most often **financial difficulty**, then mental
health, gambling, physical health and bereavement. Complaints mentioning physical or mental health are upheld a
little more often than those with no cue (37% and 36% against 31%), and complaints that mention gambling less often
(25%). The groups are small, so these differences are indicative only.

Keyword cues miss vulnerability that is described indirectly and can fire on a passing mention, so these figures
are indicative. In the dashboard (part 3) they are used to **flag** complaints for a human to review, not to decide
anything.
"""),
]

# ----------------------------------------------------------------------------- 04
N04 = [
    md("""
# 04. Similar past decisions

A score says *how likely*; a case handler also wants to know *why*, and the best evidence is how the Ombudsman
decided comparable complaints. This notebook compares four ways of finding the most similar **earlier** decisions to a
new complaint, using only the leakage-safe complaint text (`src/fos_complaints/search.py`):

* **TF-IDF** cosine similarity, **BM25** (the classic search-engine score),
* **MiniLM** sentence embeddings (the same encoder as part 2, averaged over 256-token chunks),
* **hybrid**: reciprocal-rank fusion of TF-IDF and MiniLM.

Each of the 2,900 test complaints (July 2025 to September 2026) searches the 7,902 decisions from 2022 to June 2025.
There are no human relevance judgements, so the proxies are: are the top 10 about the same root-cause theme, the same
product and the same firm, and do the outcomes of the 25 nearest past decisions predict this complaint's outcome?
"""),
    SETUP,
    code("""
ev = pd.read_csv(T / "retrieval_eval.csv")
ev.set_index("method").style.format("{:.3f}")
"""),
    md("""
* **All four methods find relevant precedents:** about 9 of the top 10 are the same product and 6-7 the same
  root-cause theme, against about 1 in 10 by chance.
* **The embeddings find the same firm far more often** than BM25 (58% against 27%): they pick up how a firm's
  complaints are described, not only the words. **BM25 is best on theme**, because it rewards the rare words that name
  the problem ("chargeback", "Cifas").
* **The hybrid takes the best of both** (highest product and firm match, theme close to the best).
* **The neighbours' outcomes are as predictive as the classifier.** The share upheld among the 25 nearest past
  decisions scores an AUC of about 0.64 on the test period, the same as the TF-IDF model in part 2. Retrieval is
  therefore not just an explanation: it is an independent, transparent estimate that a case handler can read case by
  case.

The dashboard uses the hybrid for precomputed neighbours of every decision, and TF-IDF for pasted text (so it runs
without a transformer on a small server).
"""),
    md("## A worked example"),
    code("""
dec = pd.read_parquet(ROOT / "app/data/decisions.parquet").set_index("drn")
nb = pd.read_parquet(ROOT / "app/data/neighbours.parquet")
ex = dec[(dec.split == "test") & (dec.theme == "Irresponsible lending")].index[3]
r = dec.loc[ex]
print(ex, "|", r.date, "|", r.firm, "|", "upheld" if r.upheld else "not upheld")
print("\\nCOMPLAINT:", r.complaint)
n = nb[nb.drn == ex].set_index("neighbour").join(dec)
print(f"\\n{int(n.upheld.sum())} of {len(n)} most similar earlier decisions were upheld")
pd.set_option("display.max_colwidth", 170)
n[["date", "firm", "theme", "upheld", "similarity", "reasoning"]].assign(
    reasoning=lambda x: x.reasoning.str.slice(0, 160) + "...").round(2)
"""),
]

BOOKS = {"01": ("01_data_and_leakage.ipynb", N01), "02": ("02_models_and_calibration.ipynb", N02), "03": ("03_root_causes_and_vulnerability.ipynb", N03),
         "04": ("04_similar_decisions.ipynb", N04)}

if __name__ == "__main__":
    which = sys.argv[1:] or list(BOOKS)
    for k in which:
        name, cells = BOOKS[k]
        write_and_run(cells, NB / name)
