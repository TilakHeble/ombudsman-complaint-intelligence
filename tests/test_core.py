"""Unit tests on small synthetic inputs: listing parser, month helpers, section splitter, leakage filter,
outcome reader, complainant type and the dataset build."""
import json
from pathlib import Path

import pandas as pd

from fos_complaints import collect, dataset, parse as P

FIX = Path(__file__).parent / "fixtures"

DECISION = """DRN-1234567
The complaint
Mr A complains that Example Bank Plc won't refund payments he made to a scam.
What happened
In 2024 Mr A was contacted by someone who said they worked for his bank's fraud team.
He moved £12,000 to a new account over two days. Example Bank didn't intervene.
Our investigator thought the bank should have stopped the second payment. The bank disagreed.
DRN-1234567
2
What I've decided - and why
I've considered all the available evidence. I think the bank should have intervened, so I uphold this
complaint.
I've also thought about the second payment.
Putting things right
Example Bank should refund the second payment with interest.
My final decision
For the reasons above, I uphold this complaint and direct Example Bank Plc to pay Mr A as set out.
Jane Smith
Ombudsman
"""

PROVISIONAL = """The complaint
Mr and Mrs C say Lender Ltd lent to them irresponsibly.
What happened
Mr and Mrs C took a loan in 2021. They say the repayments were unaffordable from the start.
I issued a provisional decision in May. I said I didn't think the lender acted unfairly.
Neither party sent anything further.
What I've decided - and why
Having reviewed the file again I see no reason to depart from my provisional findings.
My final decision
I don't uphold this complaint.
"""


# ----------------------------------------------------------------------------- collection helpers
def test_parse_listing_fields():
    html = (FIX / "listing.html").read_text()
    assert collect.parse_total(html) == 1264
    rows = collect.parse_listing(html)
    assert [r.drn for r in rows] == ["DRN-5197354", "DRN-5163116"]
    a, b = rows
    assert a.date == "2025-01-31" and b.date == "2025-01-02"
    assert a.business == "Sainsbury's Bank Plc" and a.outcome == "Not upheld" and b.outcome == "Upheld"
    assert a.product == "Banking and Payments" and b.product == "Mortgages"
    assert a.pages == 3 and b.pages == 1
    assert a.url == "https://www.financial-ombudsman.org.uk/decision/DRN-5197354.pdf"
    assert "(3 pages)" not in a.snippet


def test_months_and_bounds():
    assert collect.months("2024-11", "2025-02") == ["2024-11", "2024-12", "2025-01", "2025-02"]
    assert collect.month_bounds("2024-02") == ("2024-02-01", "2024-02-29")
    assert collect.month_bounds("2025-12") == ("2025-12-01", "2025-12-31")


def test_search_params_filters():
    p = collect.search_params(1, "2025-01-01", "2025-01-31", start=20, upheld=True)
    assert p["IndustrySectorID[1]"] == 1 and p["IsUpheld[1]"] == 1 and p["Start"] == 20


# ----------------------------------------------------------------------------- parsing
def test_sections_split_and_page_headers_removed():
    d = P.split_sections(DECISION)
    assert d.order == ["complaint", "background", "findings", "final"]
    assert "DRN-1234567" not in d.sections["background"]
    assert d.sections["complaint"].startswith("Mr A complains")


def test_wrapped_word_is_not_a_heading():
    d = P.split_sections(DECISION)
    assert "second payment" in d.sections["findings"]
    assert "considered" not in d.sections["complaint"]


def test_leakage_sentences_removed():
    out = P.parse(DECISION)
    t = out["model_text"]
    assert "scam" in t and "£12,000" in t
    assert "investigator" not in t.lower() and "uphold" not in t.lower()
    assert out["n_sent_dropped"] >= 1


def test_background_cut_at_provisional_decision():
    out = P.parse(PROVISIONAL)
    assert "unaffordable" in out["model_text"]
    assert "provisional" not in out["model_text"].lower()
    assert "didn't think" not in out["model_text"]
    assert out["has_provisional"]


def test_case_history_after_investigator_is_cut():
    txt = DECISION.replace("The bank disagreed.", "They thought the bank should refund the money. The bank disagreed.")
    out = P.parse(txt)["model_text"]
    assert "They thought" not in out and "disagreed" not in out and "didn't intervene" in out


def test_firm_names_unified():
    s = pd.Series(["NATIONAL WESTMINSTER BANK PUBLIC LIMITED COMPANY", "National Westminster Bank Plc",
                   "National Westminster Bank Plc", "Monzo Bank Limited"])
    f = dataset.firm_name(s)
    assert f.iloc[0] == f.iloc[1] == "National Westminster Bank Plc" and f.iloc[3] == "Monzo Bank Ltd"


def test_outcome_from_final_section():
    assert P.parse(DECISION)["text_outcome"] == "upheld"
    assert P.parse(PROVISIONAL)["text_outcome"] == "not upheld"
    assert P.outcome_from_text("I uphold this complaint in part.") == "partly upheld"
    assert P.outcome_from_text("I do not uphold Mrs B's complaint.") == "not upheld"
    assert P.outcome_from_text("I'm unable to uphold the complaint.") == "not upheld"
    assert P.outcome_from_text("it is my final decision that the complaint is not upheld.") == "not upheld"
    assert P.outcome_from_text("I've decided not to uphold Mr D's complaint.") == "not upheld"
    assert P.outcome_from_text("I don't intend to uphold this complaint.") == "not upheld"
    assert P.outcome_from_text("") is None


def test_complainant_and_representative():
    assert P.complainant("Mr A complains that the bank...") == "Mr"
    assert P.complainant("Mr and Mrs C say the lender...") == "joint"
    assert P.complainant("Miss J complains about...") == "Mrs/Ms/Miss"
    assert P.complainant("B Ltd complains that its bank closed its account.") == "business"
    rep = P.parse(DECISION.replace("Mr A complains", "Mr A, represented by a claims management company, "
                                                     "complains"))
    assert rep["represented"] and not P.parse(DECISION)["represented"]


def test_normalise_quotes_and_hyphens():
    t = P.normalise("Mr A’s bank – the pay-\nments were “blocked”")
    assert "Mr A's" in t and "payments" in t and '"blocked"' in t


# ----------------------------------------------------------------------------- dataset build
def test_build_filters_and_splits(tmp_path):
    base = {"url": "", "business": "Example Bank Plc", "product": "Banking and Payments", "pages": 2,
            "snippet": "", "sector": 1, "n_pdf_pages": 2}
    long_bg = " ".join(["He made several payments to a new payee over two days."] * 8)
    rows = [
        {**base, "drn": "DRN-1", "date": "2023-05-01", "month": "2023-05", "outcome": "Upheld",
         "text": DECISION.replace("Example Bank didn't intervene.", long_bg)},
        {**base, "drn": "DRN-2", "date": "2025-08-01", "month": "2025-08", "outcome": "Not upheld",
         "text": PROVISIONAL.replace("They say the repayments", long_bg + " They say the repayments")},
        {**base, "drn": "DRN-3", "date": "2025-02-01", "month": "2025-02", "outcome": "Upheld",
         "text": "unparseable"},
        {**base, "drn": "DRN-1", "date": "2023-05-01", "month": "2023-05", "outcome": "Upheld",
         "text": DECISION},  # duplicate reference
    ]
    p = tmp_path / "d.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows))
    df, q = dataset.build(dataset.load_raw(p))
    assert list(df.drn) == ["DRN-1", "DRN-2"]
    assert list(df.split) == ["train", "test"] and list(df.upheld) == [1, 0]
    assert q.set_index("step").loc["... agrees with listing outcome", "rows"] == 2
    assert isinstance(df.date.iloc[0], pd.Timestamp)
