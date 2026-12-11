"""Similar past decisions: search the Ombudsman's earlier decisions for complaints like this one.

A case handler with a new complaint wants to know how the Ombudsman decided comparable cases. Every method searches
the leakage-safe complaint text of **earlier** decisions (train and validation periods) and returns the most similar,
with their outcome and the opening of the ombudsman's reasoning.

Methods compared (`evaluate`):
    tfidf      cosine similarity of TF-IDF vectors (words and bigrams)
    bm25       Okapi BM25 on words
    minilm     cosine similarity of MiniLM-L6 sentence embeddings (average over 256-token chunks)
    hybrid     reciprocal-rank fusion of tfidf and minilm

There are no human relevance judgements, so retrieval is scored on proxies a case handler would care about:
the share of the top 10 that are about the same root-cause theme and the same product, and whether the outcomes of
the nearest past decisions predict this complaint's outcome (kNN AUC).

    PYTHONPATH=src python -m fos_complaints.search
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score

from . import modeling as M

EMB = "all-MiniLM-L6-v2"


_BOILER = re.compile(r"considered all the (available )?evidence|fair and reasonable|in the circumstances of this "
                     r"complaint|read and considered|we've (explained|set out) how we handle|on our website|"
                     r"familiar with all the rules|relevant law and regulations|regulator's rules|"
                     r"i've (also )?taken into account|i have (also )?taken into account|summarised|my own words|"
                     r"rules that govern this service|doesn't mean i've not considered|"
                     r"not (respond|responded) to (every|each) (point|individual)|informal service", re.I)


def reasoning_excerpt(findings: str, n_sent: int = 3, max_chars: int = 600) -> str:
    """The opening of the ombudsman's reasoning, skipping the standard 'I've considered all the evidence' line."""
    from .parse import sentences
    ss = [s for s in sentences(findings or "")
          if not _BOILER.search(s) and not s[:1].islower()]
    out = " ".join(ss[:n_sent])
    return out[:max_chars].rsplit(" ", 1)[0] + "..." if len(out) > max_chars else out


class TfidfIndex:
    def __init__(self, texts):
        self.vec = TfidfVectorizer(min_df=2, max_df=0.5, ngram_range=(1, 2), sublinear_tf=True,
                                   stop_words="english", strip_accents="unicode", max_features=200000)
        self.X = self.vec.fit_transform(texts)

    def scores(self, queries) -> np.ndarray:
        return (self.vec.transform(queries) @ self.X.T).toarray()


class BM25Index:
    """Okapi BM25 as a sparse matrix product (k1=1.5, b=0.75), fast enough for thousands of queries."""

    def __init__(self, texts, k1: float = 1.5, b: float = 0.75):
        from sklearn.feature_extraction.text import CountVectorizer
        self.cv = CountVectorizer(token_pattern=r"[a-z0-9£]+", lowercase=True, min_df=2)
        tf = self.cv.fit_transform(texts).tocsr().astype(np.float64)
        n = tf.shape[0]
        df = np.bincount(tf.indices, minlength=tf.shape[1])
        idf = np.log(1 + (n - df + 0.5) / (df + 0.5))
        dl = np.asarray(tf.sum(1)).ravel()
        denom_row = k1 * (1 - b + b * dl / dl.mean())
        tf.data = tf.data * (k1 + 1) / (tf.data + np.repeat(denom_row, np.diff(tf.indptr)))
        self.W = tf.multiply(idf).tocsr()

    def scores(self, queries) -> np.ndarray:
        q = self.cv.transform(queries)
        q.data[:] = 1.0
        return (q @ self.W.T).toarray()


def rrf(*score_mats, k: int = 60) -> np.ndarray:
    """Reciprocal-rank fusion: sum of 1 / (k + rank) across methods."""
    out = 0
    for S in score_mats:
        ranks = (-S).argsort(1).argsort(1)
        out = out + 1.0 / (k + ranks + 1)
    return out


def load_embeddings() -> pd.DataFrame:
    E = np.load(M.MODELS / f"embeddings_{EMB}.npy").astype(np.float32)
    drn = pd.read_parquet(M.MODELS / f"embeddings_{EMB}_drn.parquet").iloc[:, 0].values
    return pd.DataFrame(E, index=drn)


def evaluate(k: int = 10, k_outcome: int = 25, n_queries: int | None = None, seed: int = 0) -> pd.DataFrame:
    tr, va, te = M.load()
    corpus = pd.concat([tr, va], ignore_index=True)
    q = te if n_queries is None else te.sample(n_queries, random_state=seed)
    E = load_embeddings()
    S = {}
    S["tfidf"] = TfidfIndex(corpus.model_text).scores(q.model_text)
    S["bm25"] = BM25Index(corpus.model_text).scores(q.model_text)
    S["minilm"] = E.loc[q.drn].values @ E.loc[corpus.drn].values.T
    S["hybrid"] = rrf(S["tfidf"], S["minilm"])
    A = lambda s: np.asarray(s, dtype=object)       # plain arrays (pandas string arrays are 1-D only)
    c_theme, c_prod, c_firm = A(corpus.theme), A(corpus["product"]), A(corpus.firm)
    rows, theme_q = [], A(q.theme)
    for name, Sm in S.items():
        top = np.argsort(-Sm, axis=1)
        tk = top[:, :k]
        same_theme = (c_theme[tk] == theme_q[:, None])[theme_q != "Other"].mean()
        same_prod = (c_prod[tk] == A(q["product"])[:, None]).mean()
        same_firm = (c_firm[tk] == A(q.firm)[:, None]).mean()
        knn = corpus.upheld.values[top[:, :k_outcome]].mean(1)
        rows.append({"method": name, f"same theme @{k}": same_theme, f"same product @{k}": same_prod,
                     f"same firm @{k}": same_firm, f"kNN outcome AUC (k={k_outcome})": roc_auc_score(q.upheld, knn)})
    # what chance would give
    rnd = np.random.default_rng(seed).integers(0, len(corpus), size=(len(q), k))
    rows.append({"method": "random", f"same theme @{k}": (c_theme[rnd] == theme_q[:, None])[theme_q != "Other"].mean(),
                 f"same product @{k}": (c_prod[rnd] == A(q["product"])[:, None]).mean(),
                 f"same firm @{k}": (c_firm[rnd] == A(q.firm)[:, None]).mean(),
                 f"kNN outcome AUC (k={k_outcome})": 0.5})
    return pd.DataFrame(rows)


def build_app_corpus() -> pd.DataFrame:
    """Compact table for the dashboard: every decision with display fields and scores, no full text."""
    tr, va, te = M.load()
    d = pd.concat([tr, va, te], ignore_index=True)
    preds = pd.read_parquet(M.TABLES / "predictions.parquet")[["drn", "tfidf", "ft_all-MiniLM-L6-v2"]]
    d = d.merge(preds, on="drn", how="left")
    out = pd.DataFrame({
        "drn": d.drn, "date": d.date.dt.date.astype(str), "split": d.split, "firm": d.firm, "product": d["product"],
        "theme": d.theme, "vulnerability": d.vulnerability, "represented": d.represented, "upheld": d.upheld,
        "complaint": d.complaint.str.slice(0, 600), "model_text": d.model_text,
        "reasoning": [reasoning_excerpt(f) for f in d.findings],
        "score_tfidf": d.tfidf, "score_transformer": d["ft_all-MiniLM-L6-v2"],
    })
    return out


def neighbours_table(k: int = 10) -> pd.DataFrame:
    """Precomputed hybrid neighbours for every decision, searching only decisions dated before it."""
    tr, va, te = M.load()
    d = pd.concat([tr, va, te], ignore_index=True).sort_values("date").reset_index(drop=True)
    E = load_embeddings().loc[d.drn].values
    idx = TfidfIndex(d.model_text)
    rows = []
    dates, drns = d.date.values, np.asarray(d.drn, dtype=object)
    for b in range(0, len(d), 500):
        sl = slice(b, min(b + 500, len(d)))
        S1 = idx.X[sl] @ idx.X.T
        S1 = S1.toarray()
        S2 = E[sl] @ E.T
        for j, i in enumerate(range(sl.start, sl.stop)):
            earlier = np.where(dates < dates[i])[0]
            if len(earlier) == 0:
                continue
            f = rrf(S1[j:j + 1, earlier], S2[j:j + 1, earlier])[0]
            top = earlier[np.argsort(-f)[:k]]
            cos = S2[j, top]
            rows += [{"drn": drns[i], "rank": r + 1, "neighbour": drns[t], "similarity": float(c)}
                     for r, (t, c) in enumerate(zip(top, cos))]
    return pd.DataFrame(rows)


def main():
    build_app()
    ev = evaluate()
    ev.round(3).to_csv(M.TABLES / "retrieval_eval.csv", index=False)
    print(ev.round(3).to_string(index=False))



def build_app(k: int = 10) -> None:
    """Write the dashboard's data: decision table, precomputed neighbours, and the TF-IDF scoring model."""
    import json

    import joblib
    from sklearn.linear_model import LogisticRegression

    from .experiments import tfidf
    out = M.ROOT / "app" / "data"
    out.mkdir(parents=True, exist_ok=True)
    build_app_corpus().to_parquet(out / "decisions.parquet", index=False, compression="zstd")
    neighbours_table(k).to_parquet(out / "neighbours.parquet", index=False, compression="zstd")
    tr, _, _ = M.load()
    C = json.loads((M.TABLES / "baseline_params.json").read_text())["tfidf"]
    vec = tfidf().fit(tr.model_text)
    model = LogisticRegression(C=C, max_iter=4000).fit(vec.transform(tr.model_text), tr.upheld)
    joblib.dump({"vec": vec, "model": model, "train_rate": float(tr.upheld.mean())},
                M.MODELS / "tfidf_app.joblib", compress=3)


if __name__ == "__main__":
    main()
