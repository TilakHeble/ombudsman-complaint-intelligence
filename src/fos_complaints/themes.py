"""Root-cause themes and vulnerability signals, from transparent keyword rules.

These are descriptive labels for analysis and for the dashboard, not model targets: a model trained to reproduce
keyword rules would only learn the rules back. Themes are matched on the complaint section first (what the customer
says went wrong); if nothing matches there, the facts are searched.
"""
from __future__ import annotations

import re

import pandas as pd

# order matters: the first matching theme is the primary theme
THEMES: list[tuple[str, str]] = [
    ("Scams (authorised push payment)", r"\bscam|\bscammer|fraudster|safe account|\bAPP\b|authorised push payment|"
                                         r"romance|investment fraud|impersonat|purchase scam|crypto"),
    ("Unauthorised or disputed payments", r"didn't (make|authorise)|did not (make|authorise)|unauthoris|"
                                          r"disputed (transaction|payment)|stolen|lost (his|her|their) (card|phone)"),
    ("Irresponsible lending", r"irresponsibl|unaffordab|affordability|shouldn't have (lent|been given|approved)|"
                              r"should not have (lent|been given|approved)|lend(ing)? responsibly"),
    ("Car finance and goods quality", r"hire purchase|conditional sale|\bcar\b|vehicle|motorbike|\bvan\b"),
    ("Section 75 and chargeback", r"section 75|\bs ?75\b|chargeback|charge back|consumer credit act"),
    ("Account closure, blocks and reviews", r"clos(e|ed|ing|ure) (of )?(his|her|their|its|the)? ?accounts?|"
                                            r"block(ed|ing)? (his|her|their|its|the)? ?(account|payment|card)|"
                                            r"restrict|froze|frozen|freez|account review|know your customer|\bKYC\b"),
    ("Fraud markers (Cifas) and credit files", r"cifas|fraud marker|credit (file|record|report)|default"),
    ("Mortgages and interest rates", r"mortgage|interest[- ]only|product transfer|remortgag|redemption|"
                                     r"early repayment charge|\bERC\b|tracker|standard variable rate"),
    ("Arrears, debt and collections", r"arrears|debt collect|financial difficult|forbearance|repayment plan|"
                                      r"payment holiday|collections"),
    ("Charges, fees and interest", r"\bcharges?\b|\bfees?\b|overdraft|interest (rate|charged)"),
    ("Service, delays and communication", r"delay|poor service|customer service|communicat|didn't respond|"
                                          r"did not respond|kept waiting|hold for"),
]
_THEME_RE = [(n, re.compile(p, re.I)) for n, p in THEMES]
OTHER = "Other"

VULNERABILITY: dict[str, str] = {
    "bereavement": r"bereave|passed away|death of (his|her|their)|died|late (husband|wife|father|mother|partner)",
    "mental health": r"mental health|anxiety|depress|bipolar|\bPTSD\b|suicid|psychiatr|panic attack",
    "physical health": r"cancer|terminal|stroke|hospital|chemotherapy|surgery|serious(ly)? ill|illness|disab",
    "age or cognition": r"dementia|alzheimer|elderly|in (his|her) (80|90)s|aged (8|9)\d|cognitive",
    "financial difficulty": r"financial difficult|struggling financially|money worries|benefits|universal credit|"
                            r"debt management|\bIVA\b|bankrupt",
    "gambling": r"gambl|betting|casino",
    "abuse or coercion": r"domestic abuse|coercive|controlling (partner|relationship)|financial abuse",
}
_VUL_RE = {k: re.compile(p, re.I) for k, p in VULNERABILITY.items()}


def themes_of(complaint: str, background: str = "") -> list[str]:
    """All matching themes, in priority order; the complaint section decides when it matches anything."""
    for text in (complaint, background):
        hit = [n for n, rx in _THEME_RE if rx.search(text or "")]
        if hit:
            return hit
    return [OTHER]


def vulnerability_of(text: str) -> list[str]:
    return [k for k, rx in _VUL_RE.items() if rx.search(text or "")]


def annotate(df: pd.DataFrame) -> pd.DataFrame:
    """Add theme (primary), themes (all) and vulnerability columns. Vulnerability is searched in the model input,
    i.e. what is known when the complaint arrives."""
    t = [themes_of(c, m) for c, m in zip(df.complaint, df.model_text)]
    v = [vulnerability_of(x) for x in df.model_text]
    out = df.copy()
    out["theme"] = [x[0] for x in t]
    out["themes"] = ["; ".join(x) for x in t]
    out["vulnerability"] = ["; ".join(x) for x in v]
    out["vulnerable"] = [bool(x) for x in v]
    return out
