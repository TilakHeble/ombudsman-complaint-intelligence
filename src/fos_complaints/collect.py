"""Collect Financial Ombudsman Service final decisions.

The decisions database (https://www.financial-ombudsman.org.uk/businesses/resolving-complaint/ombudsman-decisions)
lists every final decision published since April 2013: reference (DRN), date, business, outcome (upheld /
not upheld), product tag, and a PDF of the full decision. robots.txt does not disallow it.

Design
------
* **Stratified random sample by month.** For each month the listing is sorted by date and has `total` results,
  10 per page. We draw `per_month` decisions by picking random result pages (seeded), so every month is
  represented equally and the sample is random within the month.
* **Population counts.** For each month we also record the total number of decisions and the number upheld
  (two cheap listing requests), so the sample's uphold rate can be checked against the population.
* **Text extracted locally** with pypdf; only text is kept (one JSON line per decision), plus a handful of raw
  PDFs as test fixtures.
* **Polite and resumable.** A small thread pool with a global rate limit (default 4 requests/second), retries
  with back-off, and a checkpoint file: re-running skips decisions already collected.

Usage
-----
    PYTHONPATH=src python -m fos_complaints.collect --start 2022-01 --end 2026-09 --per-month 200
"""
from __future__ import annotations

import argparse
import io
import json
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
SITE = "https://www.financial-ombudsman.org.uk"
SEARCH = SITE + "/businesses/resolving-complaint/ombudsman-decisions/search"
SECTORS = {
    1: "Banking, credit and mortgages",
    2: "Investment and pensions",
    3: "Insurance (excluding PPI)",
    4: "Payment protection insurance (PPI)",
    5: "Claims management",
    6: "Funeral plans",
}
HEADERS = {"User-Agent": "ombudsman-complaint-intelligence research project (github.com/TilakHeble)"}
PAGE_SIZE = 10


# ----------------------------------------------------------------------------- listing pages
@dataclass
class Listing:
    drn: str
    url: str
    date: str          # ISO date
    business: str
    outcome: str       # "Upheld" | "Not upheld"
    product: str       # tag shown on the listing, e.g. "Banking and Payments"
    pages: int | None
    snippet: str


def month_bounds(ym: str) -> tuple[str, str]:
    y, m = map(int, ym.split("-"))
    first = date(y, m, 1)
    nxt = date(y + (m == 12), m % 12 + 1, 1)
    last = date.fromordinal(nxt.toordinal() - 1)
    return first.isoformat(), last.isoformat()


def months(start: str, end: str) -> list[str]:
    y, m = map(int, start.split("-"))
    ey, em = map(int, end.split("-"))
    out = []
    while (y, m) <= (ey, em):
        out.append(f"{y:04d}-{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def search_params(sector: int, date_from: str, date_to: str, start: int = 0,
                  upheld: bool | None = None) -> dict:
    p = {"Keyword": "", "BusinessName": "", f"IndustrySectorID[{sector}]": sector,
         "DateFrom": date_from, "DateTo": date_to, "Sort": "date", "Start": start}
    if upheld is not None:
        p[f"IsUpheld[{int(upheld)}]"] = int(upheld)
    return p


_TOTAL = re.compile(r"returned\s+([\d,]+)\s+results?", re.I)
_DATE = re.compile(r"(\d{1,2}) (\w{3}) (\d{4})")
_MONTHS = {m: i for i, m in enumerate(
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], 1)}


def parse_total(html: str) -> int:
    m = _TOTAL.search(html)
    return int(m.group(1).replace(",", "")) if m else 0


def parse_listing(html: str) -> list[Listing]:
    """Parse one results page into Listing records."""
    soup = BeautifulSoup(html, "html.parser")
    out = []
    for a in soup.select("ul.search-results a.search-result"):
        href = a.get("href", "")
        drn_m = re.search(r"(DRN-\d+)", href) or re.search(r"(DRN-\d+)", a.get_text(" "))
        if not drn_m:
            continue
        main = a.select_one(".search-result__info-main")
        parts = [s.strip() for s in main.get_text("\n").split("\n") if s.strip()] if main else []
        d = _DATE.search(parts[0]) if parts else None
        iso = (f"{int(d.group(3)):04d}-{_MONTHS.get(d.group(2), 0):02d}-{int(d.group(1)):02d}" if d else "")
        outcome = parts[-1] if parts else ""
        business = " ".join(parts[1:-1]) if len(parts) > 2 else ""
        tag = a.select_one(".search-result__tag")
        desc = a.select_one(".search-result__desc")
        desc_txt = re.sub(r"\s+", " ", desc.get_text(" ")).strip() if desc else ""
        pages = re.search(r"\((\d+) pages?\)", desc_txt)
        out.append(Listing(
            drn=drn_m.group(1), url=requests.compat.urljoin(SITE + "/", href.lstrip("/")),
            date=iso, business=business, outcome=outcome,
            product=tag.get_text(strip=True) if tag else "",
            pages=int(pages.group(1)) if pages else None,
            snippet=re.sub(r"\(\d+ pages?\)\s*$", "", desc_txt).strip()))
    return out


# ----------------------------------------------------------------------------- HTTP
class Client:
    """requests.Session with a global rate limit shared across threads, and retries."""

    def __init__(self, rate: float = 4.0, retries: int = 5):
        self.s = requests.Session()
        self.s.headers.update(HEADERS)
        self.gap = 1.0 / rate
        self.retries = retries
        self._lock = threading.Lock()
        self._next = 0.0

    def _wait(self):
        with self._lock:
            now = time.monotonic()
            t = max(now, self._next)
            self._next = t + self.gap
        time.sleep(max(0.0, t - now))

    def get(self, url, **kw) -> requests.Response:
        for k in range(self.retries):
            self._wait()
            try:
                r = self.s.get(url, timeout=60, **kw)
                if r.status_code == 200:
                    return r
                if r.status_code in (404, 410):
                    r.raise_for_status()
            except requests.HTTPError:
                raise
            except requests.RequestException:
                pass
            time.sleep(2 ** k)
        raise RuntimeError(f"failed after {self.retries} attempts: {url}")


def pdf_text(data: bytes) -> tuple[str, int]:
    from pypdf import PdfReader
    reader = PdfReader(io.BytesIO(data))
    pages = [(p.extract_text() or "") for p in reader.pages]
    return "\n\n".join(pages), len(pages)


# ----------------------------------------------------------------------------- pipeline
def collect(start: str, end: str, per_month: int, sector: int = 1, rate: float = 4.0,
            workers: int = 4, seed: int = 7, out_dir: Path = RAW, keep_pdfs: int = 25) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_dir = out_dir / "sample_pdfs"
    pdf_dir.mkdir(exist_ok=True)
    dec_path = out_dir / "decisions.jsonl"
    pop_path = out_dir / "population_by_month.csv"
    done = set()
    if dec_path.exists():
        with dec_path.open() as f:
            done = {json.loads(line)["drn"] for line in f if line.strip()}
    cli = Client(rate=rate)
    rng = random.Random(seed)
    pop_rows = []
    lock = threading.Lock()
    kept = len(list(pdf_dir.glob("*.pdf")))

    def fetch_decision(item: Listing, month: str):
        nonlocal kept
        try:
            r = cli.get(item.url)
            text, n = pdf_text(r.content)
            rec = {**asdict(item), "month": month, "sector": sector, "n_pdf_pages": n, "text": text}
        except Exception as e:  # keep going; record the failure
            rec = {**asdict(item), "month": month, "sector": sector, "error": str(e)[:200], "text": ""}
            r = None
        with lock:
            with dec_path.open("a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if r is not None and kept < keep_pdfs:
                (pdf_dir / f"{item.drn}.pdf").write_bytes(r.content)
                kept += 1

    for ym in months(start, end):
        d0, d1 = month_bounds(ym)
        total = parse_total(cli.get(SEARCH, params=search_params(sector, d0, d1)).text)
        upheld = parse_total(cli.get(SEARCH, params=search_params(sector, d0, d1, upheld=True)).text)
        pop_rows.append({"month": ym, "sector": sector, "total": total, "upheld": upheld})
        n_pages = (total + PAGE_SIZE - 1) // PAGE_SIZE
        want_pages = min(n_pages, (per_month + PAGE_SIZE - 1) // PAGE_SIZE)
        pages = sorted(rng.sample(range(n_pages), want_pages)) if n_pages else []
        items: list[Listing] = []
        with ThreadPoolExecutor(workers) as ex:
            futs = [ex.submit(cli.get, SEARCH, params=search_params(sector, d0, d1, start=p * PAGE_SIZE))
                    for p in pages]
            for fu in as_completed(futs):
                try:
                    items += parse_listing(fu.result().text)
                except Exception as e:
                    print("  listing page failed:", e)
        items = [i for i in items if i.drn not in done][:per_month]
        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(lambda it: fetch_decision(it, ym), items))
        done |= {i.drn for i in items}
        print(f"{ym}: {total:,} decisions ({upheld / max(total, 1):.0%} upheld); collected {len(items)}",
              flush=True)
        _write_population(pop_path, pop_rows)


def _write_population(path: Path, rows: list[dict]) -> None:
    import pandas as pd
    new = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path)
        new = pd.concat([old[~old.set_index(["month", "sector"]).index.isin(
            new.set_index(["month", "sector"]).index)], new])
    new.sort_values(["sector", "month"]).to_csv(path, index=False)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default="2022-01")
    ap.add_argument("--end", default="2026-09")
    ap.add_argument("--per-month", type=int, default=200)
    ap.add_argument("--sector", type=int, default=1, choices=sorted(SECTORS))
    ap.add_argument("--rate", type=float, default=4.0, help="max requests per second (all threads)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args(argv)
    collect(a.start, a.end, a.per_month, a.sector, a.rate, a.workers, a.seed)


if __name__ == "__main__":
    main()
