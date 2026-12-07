"""Baselines on the leakage-safe input. Trained on 2022-2024, tuned on H1 2025, scored once on Jul 2025-Sep 2026.

    PYTHONPATH=src python -m fos_complaints.experiments

Writes outputs/tables/benchmark_baselines.csv and outputs/tables/predictions.parquet (one score column per model).
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import modeling as M


def meta_encoder() -> ColumnTransformer:
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), M.META_CAT),
        ("num", StandardScaler(), M.META_BIN + ["log_words"]),
    ])


def tfidf() -> TfidfVectorizer:
    return TfidfVectorizer(min_df=5, max_df=0.9, max_features=80000, ngram_range=(1, 2), sublinear_tf=True,
                           strip_accents="unicode")


def tune_lr(Xtr, ytr, Xva, yva, grid=(0.03, 0.1, 0.3, 1, 3, 10)):
    best = max(((roc_auc_score(yva, LogisticRegression(C=c, max_iter=4000).fit(Xtr, ytr)
                               .predict_proba(Xva)[:, 1]), c) for c in grid))
    return LogisticRegression(C=best[1], max_iter=4000).fit(Xtr, ytr), best[1]


def run():
    tr, va, te = M.load()
    M.TABLES.mkdir(parents=True, exist_ok=True)
    M.MODELS.mkdir(parents=True, exist_ok=True)
    preds = {s: pd.DataFrame({"drn": d.drn, "split": s, "month": d.month, "upheld": d.upheld})
             for s, d in (("train", tr), ("valid", va), ("test", te))}
    chosen = {}

    # 1. base rate
    for s in preds:
        preds[s]["base_rate"] = tr.upheld.mean()

    # 2. intake facts only (product, complainant, firm, theme, representative, vulnerability cues, length)
    enc = meta_encoder().fit(tr)
    m, chosen["intake_facts"] = tune_lr(enc.transform(tr), tr.upheld, enc.transform(va), va.upheld)
    for s, d in (("train", tr), ("valid", va), ("test", te)):
        preds[s]["intake_facts"] = m.predict_proba(enc.transform(d))[:, 1]

    # 3. TF-IDF words and bigrams
    vec = tfidf().fit(tr.model_text)
    X = {s: vec.transform(d.model_text) for s, d in (("train", tr), ("valid", va), ("test", te))}
    m_t, chosen["tfidf"] = tune_lr(X["train"], tr.upheld, X["valid"], va.upheld)
    for s in preds:
        preds[s]["tfidf"] = m_t.predict_proba(X[s])[:, 1]

    # 4. TF-IDF + intake facts
    Z = {s: sparse.hstack([X[s], sparse.csr_matrix(enc.transform(d))]).tocsr()
         for s, d in (("train", tr), ("valid", va), ("test", te))}
    m_z, chosen["tfidf_facts"] = tune_lr(Z["train"], tr.upheld, Z["valid"], va.upheld)
    for s in preds:
        preds[s]["tfidf_facts"] = m_z.predict_proba(Z[s])[:, 1]

    joblib.dump({"vec": vec, "enc": enc, "model": m_z}, M.MODELS / "tfidf_facts.joblib", compress=3)
    coef = pd.Series(m_t.coef_[0], vec.get_feature_names_out())
    pd.concat([coef.nsmallest(40), coef.nlargest(40)]).rename("coef").to_csv(M.TABLES / "tfidf_terms.csv")
    pd.concat(preds.values()).to_parquet(M.TABLES / "predictions.parquet", index=False)
    (M.TABLES / "baseline_params.json").write_text(json.dumps({k: float(v) for k, v in chosen.items()}, indent=1))
    print(benchmark().round(3).to_string(index=False))


def benchmark(models=None) -> pd.DataFrame:
    """Validation and test metrics for every model column in predictions.parquet, raw and recalibrated."""
    p = pd.read_parquet(M.TABLES / "predictions.parquet")
    pop = pd.read_csv(M.TABLES / "population_by_month.csv")
    base_tr = p[p.split == "train"].upheld.mean()
    models = models or [c for c in p.columns if c not in ("drn", "split", "month", "upheld")]
    va, te = p[p.split == "valid"], p[p.split == "test"]
    rows = []
    for m in models:
        rows.append({"model": m, "calibration": "raw", "split": "valid", **M.metrics(va.upheld, va[m])})
        rows.append({"model": m, "calibration": "raw", "split": "test", **M.metrics(te.upheld, te[m])})
        cal = M.platt(va[m], va.upheld)
        rows.append({"model": m, "calibration": "platt (valid)", "split": "test", **M.metrics(te.upheld, cal(te[m]))})
        now = M.recent_rate(te.month, pop)
        rows.append({"model": m, "calibration": "prior shift (last 3 months)", "split": "test",
                     **M.metrics(te.upheld, M.prior_shift(te[m], base_tr, now))})
    out = pd.DataFrame(rows)
    out.to_csv(M.TABLES / "benchmark.csv", index=False)
    return out



def add_ensemble(cols: list[str], name: str = "ensemble") -> None:
    """Average of the models' logits (no fitting, so nothing is tuned on the test period)."""
    from .modeling import expit, logit
    p = pd.read_parquet(M.TABLES / "predictions.parquet")
    p[name] = expit(np.mean([logit(p[c]) for c in cols], axis=0))
    p.to_parquet(M.TABLES / "predictions.parquet", index=False)


if __name__ == "__main__":
    run()
