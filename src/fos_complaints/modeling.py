"""Shared modelling pieces: data loading, intake features, metrics and recalibration for drift."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
TABLES = ROOT / "outputs" / "tables"
MODELS = ROOT / "outputs" / "models"

# features known when a complaint arrives (no date, no provisional-decision flag)
META_CAT = ["product", "complainant", "firm_top", "theme"]
META_BIN = ["represented", "vulnerable"]


def load(with_themes: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = pd.read_parquet(PROC / "decisions.parquet")
    if with_themes:
        from .themes import annotate
        df = annotate(df)
    top = df[df.split == "train"].firm.value_counts()
    df["firm_top"] = df.firm.where(df.firm.isin(top[top >= 40].index), "Other firm")
    df["log_words"] = np.log(df.n_words)
    return tuple(df[df.split == s].reset_index(drop=True) for s in ("train", "valid", "test"))


# ----------------------------------------------------------------------------- metrics
def top_share(y, p, frac=0.10) -> float:
    """Uphold rate among the `frac` of complaints scored most likely to be upheld."""
    y, p = np.asarray(y), np.asarray(p)
    k = max(1, int(round(frac * len(p))))
    return float(y[np.argsort(-p)[:k]].mean())


def metrics(y, p) -> dict:
    y, p = np.asarray(y), np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "brier": brier_score_loss(y, p), "log_loss": log_loss(y, p),
            "mean_pred": float(p.mean()), "upheld_rate": float(y.mean()),
            "upheld_top10": top_share(y, p, 0.10), "upheld_bottom50": float(y[np.argsort(p)[: len(p) // 2]].mean())}


def calibration_table(y, p, bins=10) -> pd.DataFrame:
    d = pd.DataFrame({"y": y, "p": p})
    d["bin"] = pd.qcut(d.p.rank(method="first"), bins, labels=False)
    return d.groupby("bin").agg(predicted=("p", "mean"), observed=("y", "mean"), n=("y", "size")).reset_index()


# ----------------------------------------------------------------------------- recalibration
def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def expit(z):
    return 1 / (1 + np.exp(-z))


def platt(p_fit, y_fit):
    """Logistic recalibration a + b*logit(p), fitted on the validation period."""
    from sklearn.linear_model import LogisticRegression
    lr = LogisticRegression(C=1e6).fit(logit(p_fit).reshape(-1, 1), y_fit)
    return lambda p: lr.predict_proba(logit(p).reshape(-1, 1))[:, 1]


def prior_shift(p, base_train: float, base_now) -> np.ndarray:
    """Bayes prior-shift correction: keep the model's likelihood ratio, swap the training uphold rate for the
    current one. `base_now` can be a scalar or one value per complaint."""
    z = logit(p) - logit(base_train) + logit(np.asarray(base_now, float))
    return expit(z)


def recent_rate(months: pd.Series, pop: pd.DataFrame, lag: int = 1, window: int = 3) -> np.ndarray:
    """Population uphold rate over the `window` months ending `lag` months before each complaint's month,
    from the Ombudsman's published monthly totals. This is information a firm would have at the time."""
    pop = pop.sort_values("month").reset_index(drop=True)
    idx = {m: i for i, m in enumerate(pop.month)}
    out = []
    for m in months:
        i = idx[m] - lag
        w = pop.iloc[max(0, i - window + 1): i + 1]
        out.append(w.upheld.sum() / w.total.sum())
    return np.array(out)
