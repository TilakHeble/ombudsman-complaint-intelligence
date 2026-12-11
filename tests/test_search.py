"""Similar-decision search helpers."""
import numpy as np

from fos_complaints import search


DOCS = ["the bank refused to refund a scam payment to a fraudster",
        "the lender gave an unaffordable loan without affordability checks",
        "mortgage interest rate went up after the fixed term ended",
        "scam payments to a fraudster posing as the bank fraud team"]


def test_bm25_and_tfidf_rank_the_matching_document_first():
    for idx in (search.BM25Index(DOCS), search.TfidfIndex(DOCS)):
        s = idx.scores(["scam fraudster refund"])
        assert s.shape == (1, 4)
        assert np.argmax(s[0]) in (0, 3) and s[0, 2] == min(s[0])


def test_rrf_rewards_agreement():
    a = np.array([[3.0, 2.0, 1.0]])
    b = np.array([[1.0, 3.0, 2.0]])
    f = search.rrf(a, b)
    assert np.argmax(f[0]) == 1          # ranked 2nd and 1st beats 1st and 3rd


def test_reasoning_excerpt_skips_boilerplate():
    f = ("I've considered all the available evidence and arguments to decide what's fair and reasonable in the "
         "circumstances of this complaint. The bank should have intervened on the second payment. "
         "So I think it should refund it.")
    out = search.reasoning_excerpt(f, n_sent=2)
    assert out.startswith("The bank should have intervened") and "considered all" not in out
