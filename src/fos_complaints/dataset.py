"""Build the modelling table from collected decisions.

    PYTHONPATH=src python -m fos_complaints.dataset

Reads data/raw/decisions.jsonl, parses every decision, applies quality filters and writes
data/processed/decisions.parquet (one row per decision) plus outputs/tables/data_quality.csv.

Temporal split (by decision date), so models are always tested on later complaints than they learnt from:
    train  2022-01 .. 2024-12
    valid  2025-01 .. 2025-06
    test   2025-07 .. 2026-09
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .parse import parse

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
TABLES = ROOT / "outputs" / "tables"

SPLITS = [("train", "2022-01-01", "2024-12-31"), ("valid", "2025-01-01", "2025-06-30"),
          ("test", "2025-07-01", "2026-12-31")]
MIN_WORDS = 40          # shorter inputs are usually parsing failures


def firm_name(s: pd.Series) -> pd.Series:
    """One spelling per firm: 'NATIONAL WESTMINSTER BANK PUBLIC LIMITED COMPANY' -> 'National Westminster Bank Plc'."""
    t = (s.fillna("").str.strip().str.replace(r"\s+", " ", regex=True)
         .str.replace(r"(?i)\bpublic limited company\b", "Plc", regex=True)
         .str.replace(r"(?i)\blimited\b", "Ltd", regex=True).str.replace(r"(?i)\bplc\b", "Plc", regex=True).str.replace(".", "", regex=False))
    key = t.str.lower()
    # display the most common original spelling within each key
    disp = pd.DataFrame({"key": key, "t": t}).groupby("key").t.agg(lambda x: x.value_counts().index[0])
    pretty = disp.where(~disp.str.isupper(), disp.str.title())
    return key.map(pretty)


def split_of(d: pd.Series) -> pd.Series:
    out = pd.Series("other", index=d.index)
    for name, a, b in SPLITS:
        out[(d >= a) & (d <= b)] = name
    return out


def load_raw(path: Path = RAW / "decisions.jsonl") -> pd.DataFrame:
    rows = [json.loads(line) for line in path.open() if line.strip()]
    return pd.DataFrame(rows).drop_duplicates("drn")


def build(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    steps = [("collected", len(raw))]
    df = raw[raw["error"].isna()].copy() if "error" in raw else raw.copy()
    df = df[df.text.fillna("").str.len() > 0]
    steps.append(("PDF text extracted", len(df)))
    parsed = pd.DataFrame([parse(t) for t in df.text], index=df.index)
    df = pd.concat([df.drop(columns=["text"]), parsed], axis=1)
    df["date"] = pd.to_datetime(df["date"])
    df["firm"] = firm_name(df["business"])
    df["upheld"] = (df.outcome.str.lower() == "upheld").astype(int)
    df["n_words"] = df.model_text.str.split().str.len()
    df["split"] = split_of(df["date"])

    has_sections = (df.complaint.str.len() > 0) & (df.background.str.len() > 0)
    df = df[has_sections]
    steps.append(("'The complaint' and 'What happened' found", len(df)))
    df = df[df.n_words >= MIN_WORDS]
    steps.append((f"model input >= {MIN_WORDS} words", len(df)))
    df = df[df.outcome.str.lower().isin(["upheld", "not upheld"])]
    steps.append(("outcome is upheld / not upheld", len(df)))

    # agreement between the listing label and the decision's own wording (a parsing and label check)
    chk = df.text_outcome.notna()
    agree = ((df.text_outcome.isin(["upheld", "partly upheld"]).astype(int) == df.upheld) & chk)
    q = pd.DataFrame(steps, columns=["step", "rows"])
    q.loc[len(q)] = ["final-decision wording read", int(chk.sum())]
    q.loc[len(q)] = ["... agrees with listing outcome", int(agree.sum())]
    cols = ["drn", "date", "month", "split", "firm", "business", "product", "outcome", "upheld", "complainant",
            "represented", "has_provisional", "pages", "n_pdf_pages", "n_words", "n_sent_kept",
            "n_sent_dropped", "model_text", "complaint", "background", "findings", "final",
            "text_outcome", "sections", "snippet"]
    return df[[c for c in cols if c in df]].sort_values("date").reset_index(drop=True), q


def main():
    PROC.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    df, q = build(load_raw())
    df.to_parquet(PROC / "decisions.parquet", index=False)
    q.to_csv(TABLES / "data_quality.csv", index=False)
    pop = RAW / "population_by_month.csv"
    if pop.exists():  # monthly totals and upheld counts for every month (small; kept in the repo)
        pd.read_csv(pop).to_csv(TABLES / "population_by_month.csv", index=False)
    print(q.to_string(index=False))
    print(df.groupby("split").agg(n=("drn", "size"), upheld=("upheld", "mean")).round(3))


if __name__ == "__main__":
    main()
