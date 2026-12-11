"""Ombudsman complaint intelligence dashboard.

Reads precomputed tables in outputs/ and app/data, and scores new complaint text live with the saved TF-IDF model
(no training and no transformer at runtime, so it runs on a small free server).
    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fos_complaints.modeling import expit, logit  # noqa: E402
from fos_complaints.themes import themes_of, vulnerability_of  # noqa: E402

T, MOD, DATA = ROOT / "outputs/tables", ROOT / "outputs/models", ROOT / "app/data"

st.set_page_config(page_title="Ombudsman complaint intelligence", page_icon="⚖️", layout="wide")


@st.cache_data
def tables():
    return {
        "pop": pd.read_csv(T / "population_by_month.csv"),
        "bench": pd.read_csv(T / "benchmark_summary.csv"),
        "themes": pd.read_csv(T / "themes_by_period.csv", index_col=0),
        "mix": pd.read_csv(T / "drift_mix_check.csv", index_col=0),
        "vul": pd.read_csv(T / "vulnerability.csv", index_col=0),
        "leak": pd.read_csv(T / "leakage_check.csv"),
        "retrieval": pd.read_csv(T / "retrieval_eval.csv"),
        "corpus": pd.read_parquet(DATA / "decisions.parquet"),
        "nbrs": pd.read_parquet(DATA / "neighbours.parquet"),
    }


@st.cache_resource
def scorer():
    return joblib.load(MOD / "tfidf_app.joblib")


@st.cache_resource
def search_index(_texts_key: int):
    from sklearn.feature_extraction.text import TfidfVectorizer
    c = tables()["corpus"]
    vec = TfidfVectorizer(min_df=2, max_df=0.5, ngram_range=(1, 2), sublinear_tf=True, stop_words="english",
                          strip_accents="unicode", max_features=200000)
    return vec, vec.fit_transform(c.model_text)


def current_rate(pop: pd.DataFrame, window: int = 3) -> tuple[float, str]:
    p = pop.sort_values("month").tail(window)
    return p.upheld.sum() / p.total.sum(), f"{p.month.iloc[0]} to {p.month.iloc[-1]}"


def score_text(text: str, pop: pd.DataFrame):
    b = scorer()
    raw = b["model"].predict_proba(b["vec"].transform([text]))[0, 1]
    now, window = current_rate(pop)
    adj = float(expit(logit(raw) - logit(b["train_rate"]) + logit(now)))
    x = b["vec"].transform([text])
    contrib = pd.Series((x.multiply(b["model"].coef_[0])).toarray()[0], b["vec"].get_feature_names_out())
    contrib = contrib[contrib != 0].sort_values()
    return raw, adj, now, window, contrib


def decision_card(r: pd.Series, sim: float | None = None):
    tag = "🟢 Upheld" if r.upheld else "⚪ Not upheld"
    head = f"**{r.drn}** · {r.date} · {r.firm} · {r['product']} · {tag}"
    if sim is not None:
        head += f" · similarity {sim:.2f}"
    with st.expander(head):
        st.caption(f"Theme: {r.theme}" + (f" · vulnerability cues: {r.vulnerability}" if r.vulnerability else ""))
        st.markdown(f"**The complaint.** {r.complaint}")
        if r.reasoning:
            st.markdown(f"**Ombudsman's reasoning (opening).** {r.reasoning}")
        st.markdown(f"[Full decision (PDF)](https://www.financial-ombudsman.org.uk/decision/{r.drn}.pdf)")


tb = tables()
pop, corpus = tb["pop"], tb["corpus"]

st.title("Ombudsman complaint intelligence")
st.caption("Financial Ombudsman Service final decisions on banking, credit and mortgages, January 2022 to "
           f"September 2026: {len(corpus):,} decisions sampled from {pop.total.sum():,}. "
           "[Code and method](https://github.com/TilakHeble/ombudsman-complaint-intelligence)")

tab1, tab2, tab3, tab4 = st.tabs(["Score a complaint", "Explore past decisions", "Trends and root causes",
                                  "Model performance"])

# ----------------------------------------------------------------------------- 1. score
with tab1:
    st.subheader("How likely is the Ombudsman to uphold this complaint?")
    examples = corpus[(corpus.split == "test") & corpus.model_text.str.len().between(500, 1500)]
    pick = st.selectbox("Start from a real complaint (July 2025 to September 2026), or paste your own below",
                        ["(paste my own)"] + [f"{r.drn} · {r.firm} · {r.theme}" for r in examples.head(60).itertuples()])
    default = "" if pick == "(paste my own)" else examples.set_index("drn").loc[pick.split(" · ")[0], "model_text"]
    text = st.text_area("Complaint and what happened (do not include the investigator's view or the decision)",
                        value=default, height=220)
    if text.strip() and len(text.split()) >= 20:
        raw, adj, now, window, contrib = score_text(text, pop)
        c1, c2, c3 = st.columns(3)
        c1.metric("Chance of being upheld", f"{adj:.0%}", help="TF-IDF model, recalibrated to the Ombudsman's "
                  f"published uphold rate for {window}")
        c2.metric("Current uphold rate (all banking decisions)", f"{now:.0%}", help=window)
        c3.metric("Before recalibration (2022-2024 rate)", f"{raw:.0%}")
        th, vul = themes_of(text), vulnerability_of(text)
        st.markdown(f"**Root-cause theme:** {th[0]}" + (f" (also: {', '.join(th[1:])})" if len(th) > 1 else ""))
        if vul:
            st.warning("Possible vulnerability cues: " + ", ".join(vul) + ". Flag for a human to review.")
        cc1, cc2 = st.columns(2)
        with cc1:
            st.markdown("**Words pushing towards upheld**")
            st.write(", ".join(contrib[contrib > 0].sort_values(ascending=False).head(12).index) or "none")
        with cc2:
            st.markdown("**Words pushing towards not upheld**")
            st.write(", ".join(contrib[contrib < 0].head(12).index) or "none")

        st.markdown("#### Similar past decisions")
        vec, X = search_index(len(corpus))
        sims = (vec.transform([text]) @ X.T).toarray()[0]
        if pick != "(paste my own)":
            this = examples.set_index("drn").loc[pick.split(" · ")[0]]
            sims[corpus.date.values >= this.date] = -1     # only decisions published before this one
        top = np.argsort(-sims)[:8]
        st.caption(f"{int(corpus.upheld.values[top].sum())} of the 8 most similar earlier decisions were upheld.")
        for i in top:
            decision_card(corpus.iloc[i], sims[i])
    else:
        st.info("Paste at least 20 words, or pick a real complaint.")

# ----------------------------------------------------------------------------- 2. explore
with tab2:
    st.subheader("Find a decision and the earlier decisions most like it")
    f1, f2, f3, f4 = st.columns(4)
    theme = f1.selectbox("Theme", ["All"] + sorted(corpus.theme.unique()))
    prod = f2.selectbox("Product", ["All"] + sorted(corpus["product"].unique()))
    firm = f3.selectbox("Firm", ["All"] + corpus.firm.value_counts().index[:80].tolist())
    outcome = f4.selectbox("Outcome", ["All", "Upheld", "Not upheld"])
    q = st.text_input("Keyword in the complaint (optional)")
    d = corpus
    if theme != "All":
        d = d[d.theme == theme]
    if prod != "All":
        d = d[d["product"] == prod]
    if firm != "All":
        d = d[d.firm == firm]
    if outcome != "All":
        d = d[d.upheld == (outcome == "Upheld")]
    if q:
        d = d[d.model_text.str.contains(q, case=False, regex=False)]
    st.caption(f"{len(d):,} decisions, {d.upheld.mean():.0%} upheld" if len(d) else "No decisions match.")
    if len(d):
        show = d.sort_values("date", ascending=False).head(300)
        sel = st.selectbox("Decision", [f"{r.drn} · {r.date} · {r.firm} · {'upheld' if r.upheld else 'not upheld'}"
                                        for r in show.itertuples()])
        r = corpus.set_index("drn").loc[sel.split(" · ")[0]]
        st.markdown(f"**{r.name}** · {r.date} · {r.firm} · {r['product']} · theme: {r.theme}")
        st.markdown(f"**The complaint.** {r.complaint}")
        if pd.notna(r.score_tfidf):
            st.caption(f"Model score (TF-IDF, before recalibration): {r.score_tfidf:.0%} · "
                       f"outcome: {'upheld' if r.upheld else 'not upheld'}")
        nb = tb["nbrs"][tb["nbrs"].drn == r.name].merge(corpus, left_on="neighbour", right_on="drn",
                                                        suffixes=("_q", ""))
        st.markdown(f"**Most similar earlier decisions** (hybrid search: TF-IDF + MiniLM embeddings) · "
                    f"{int(nb.upheld.sum())} of {len(nb)} upheld")
        for _, n in nb.iterrows():
            decision_card(n, n.similarity)

# ----------------------------------------------------------------------------- 3. trends
with tab3:
    st.subheader("Uphold rates are falling, within every kind of complaint")
    p = pop.assign(rate=pop.upheld / pop.total, month=pd.to_datetime(pop.month))
    fig = go.Figure()
    fig.add_bar(x=p.month, y=p.total, name="decisions published", yaxis="y2", marker_color="#d9e2ec", opacity=0.7)
    fig.add_scatter(x=p.month, y=p.rate, name="share upheld", line=dict(width=3, color="#1f77b4"))
    fig.update_layout(yaxis=dict(tickformat=".0%", title="share upheld", range=[0, 0.5]),
                      yaxis2=dict(overlaying="y", side="right", title="decisions per month", showgrid=False),
                      height=380, legend=dict(orientation="h", y=1.1), margin=dict(t=30))
    st.plotly_chart(fig, width="stretch")
    st.caption("All banking, credit and mortgage final decisions (population counts from the Ombudsman's database).")

    th = tb["themes"]
    per = ["2022-24", "H1 2025", "Jul 2025-Sep 2026"]
    long = pd.concat([th[[f"{x} upheld" for x in per]].set_axis(per, axis=1).stack().rename("upheld"),
                      th[[f"{x} share" for x in per]].set_axis(per, axis=1).stack().rename("share")], axis=1)
    long = long.reset_index().rename(columns={"level_0": "theme", "level_1": "period"})
    order = th.sort_values("2022-24 share").index.tolist()
    colors = {"2022-24": "#9ecae1", "H1 2025": "#4292c6", "Jul 2025-Sep 2026": "#08306b"}
    c1, c2 = st.columns(2)
    for col, x, title in ((c1, "share", "What decisions are about"), (c2, "upheld", "Share upheld")):
        f = px.bar(long, y="theme", x=x, color="period", barmode="group", orientation="h", title=title, height=560,
                   color_discrete_map=colors, category_orders={"theme": order[::-1], "period": list(colors)})
        f.update_layout(xaxis_tickformat=".0%", legend=dict(orientation="h", y=-0.12, title=None),
                        yaxis_title=None, xaxis_title=None, margin=dict(l=10, r=10))
        col.plotly_chart(f, width="stretch")
    mix = tb["mix"]
    st.markdown(f"**Is it just a change of mix?** No. At 2022-2024 uphold rates for each theme, the July 2025 to "
                f"September 2026 mix would give {mix.iloc[-1, 1]:.0%} upheld; the actual rate was "
                f"{mix.iloc[-1, 0]:.0%}.")
    st.markdown("#### Vulnerability cues")
    v = tb["vul"].reset_index().rename(columns={"vul": "cue", "index": "cue"})
    st.dataframe(v.style.format({"upheld": "{:.0%}", "decisions": "{:,.0f}"}), hide_index=True, width="content")

# ----------------------------------------------------------------------------- 4. models
with tab4:
    st.subheader("Predicting the outcome from the complaint text")
    st.markdown("Trained on 2022-2024, settings chosen on H1 2025, tested once on July 2025 to September 2026. "
                "Test scores are after recalibration to the Ombudsman's recent uphold rate.")
    bench = tb["bench"].rename(columns={"model": "Model"}).sort_values("test AUC", ascending=False)
    st.dataframe(bench.style.format({c: "{:.3f}" for c in bench.columns if c != "Model"}), hide_index=True,
                 width="stretch")
    st.markdown("**TF-IDF beats the fine-tuned transformer.** The signal at intake is weak and largely lexical "
                "(which lender, which kind of complaint), and 6,800 labelled complaints are not enough for a small "
                "CPU-trained transformer to overtake it. The transformer earns its place in the similar-decision "
                "search instead.")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Leakage check")
        st.dataframe(tb["leak"].style.format({"valid ROC AUC": "{:.3f}"}), hide_index=True)
        st.caption("A decision contains its own answer. Only the complaint and the facts are used, with the case "
                   "history at the Ombudsman removed.")
    with c2:
        st.markdown("#### Similar-decision search")
        st.dataframe(tb["retrieval"].style.format({c: "{:.3f}" for c in tb["retrieval"].columns if c != "method"}),
                     hide_index=True)
        st.caption("Test complaints searched against earlier decisions. Without human relevance labels, the "
                   "proxies are: same theme, same product, same firm, and whether neighbours' outcomes predict "
                   "this one.")
