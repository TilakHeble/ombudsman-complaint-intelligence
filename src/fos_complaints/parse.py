"""Turn the text of an Ombudsman final decision into sections and a leakage-safe model input.

A final decision follows a fixed template:

    The complaint                     what the customer says went wrong          -> INPUT
    What happened                     the facts and the firm's response          -> INPUT (cleaned)
    What I've decided - and why       the ombudsman's reasoning                  -> never used as input
    My final decision                 "I uphold / I don't uphold this complaint" -> outcome check

Decisions issued after a provisional decision add "My provisional decision", "Responses to my provisional
decision" and similar, sometimes inside "What happened". Anything that reveals the outcome (the investigator's
view, the provisional findings, "I uphold", the ombudsman's own opinion) is removed from the input, so a model
sees roughly what a firm's complaints team sees when a complaint arrives.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# canonical section -> heading patterns (matched on a whole line, case-insensitive, after normalising quotes)
HEADINGS: list[tuple[str, str]] = [
    ("complaint", r"(the )?complaints?( and background)?"),
    ("background", r"(what happened|background( to the complaint)?|what has happened|the background)"),
    ("provisional", r"(my )?provisional (decision|findings)( - extract)?|what i said provisionally|"
                    r"provisional decision findings|extract from (my )?provisional decision"),
    ("responses", r"(the )?responses? to (my )?(the )?provisional (decision|findings)|"
                  r"(further )?(submissions|comments) (since|after|following) (my )?provisional .*"),
    ("findings", r"what i(?: have|'ve| ve|’ve)? decided\s*(-|–|—|and)?\s*(and )?why|my findings|"
                 r"what i have decided and why|my (assessment|reasons?)|findings"),
    ("final", r"my (final )?decision|final decision|putting things right|"
              r"(what|how) .* (should|needs to) (do|put) .* right|redress|my award"),
]
_HEAD_RE = [(k, re.compile(rf"^\s*(?:{p})\s*:?\s*$", re.I)) for k, p in HEADINGS]

LEAK_PATTERNS = [
    r"\binvestigator", r"\badjudicator", r"\bprovisional", r"\buph[eo]ld", r"\bombudsman\b",
    r"\bmy (view|findings|decision|conclusion|thoughts)\b", r"\bi(?:'ve| have) (decided|concluded|reached|"
    r"considered|thought|looked|reviewed|found)\b", r"\bi (think|agree|disagree|find|consider|am satisfied|'m satisfied)\b",
    r"\bour (view|recommendation|initial view)\b", r"\b(view|assessment) (was|is) that\b",
    r"\bit (was|wasn't|was not) fair\b", r"\bshould (pay|refund|reimburse|compensate|put things right)\b",
]
_LEAK = re.compile("|".join(LEAK_PATTERNS), re.I)
_HISTORY = re.compile(r"\binvestigator|\badjudicator|\bprovisional|\bombudsman\b|\b(passed|referred|brought)"
                      r" (it |the complaint |his complaint |her complaint |their complaint )?to (me|us|this service"
                      r"|our service)", re.I)
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z“\"'(])")


@dataclass
class Decision:
    sections: dict[str, str] = field(default_factory=dict)
    order: list[str] = field(default_factory=list)


def normalise(text: str) -> str:
    """Clean pypdf output: quotes, dashes, page headers, hyphenated line breaks, whitespace."""
    t = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    t = t.replace("–", "-").replace("—", "-").replace(" ", " ").replace("­", "")
    t = t.replace("\r", "\n")
    lines = []
    for ln in t.split("\n"):
        s = ln.strip()
        if re.fullmatch(r"(DRN-?\s?\d{6,8}|\d{1,2}|page \d+( of \d+)?|-\s*\d+\s*-)", s, re.I):
            continue  # page header (decision reference) / page number
        lines.append(s)
    t = "\n".join(lines)
    t = re.sub(r"(\w)-\n(\w)", r"\1\2", t)          # hyphenated line breaks
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def heading_of(line: str) -> str | None:
    """Canonical section for a heading line, else None. Headings start with a capital letter and do not end
    with sentence punctuation, which rules out wrapped words such as "...uphold this / complaint." """
    s = line.strip()
    if not s or len(s) > 90 or not s[0].isupper() or s[-1] in ".,;":
        return None
    for k, rx in _HEAD_RE:
        if rx.match(s):
            return k
    return None


def split_sections(text: str) -> Decision:
    """Split normalised decision text on template headings. Text before the first heading is dropped
    (it is the reference number / letterhead). Repeated headings are concatenated."""
    d = Decision()
    cur = None
    buf: dict[str, list[str]] = {}
    for ln in normalise(text).split("\n"):
        h = heading_of(ln)
        # the template never goes back to the complaint or the facts once the reasoning has started
        if h in ("complaint", "background") and any(k in d.order for k in ("findings", "final", "provisional",
                                                                           "responses")):
            h = None
        if h:
            cur = h
            if h not in d.order:
                d.order.append(h)
            buf.setdefault(h, [])
            continue
        if cur:
            buf[cur].append(ln)
    for k, v in buf.items():
        d.sections[k] = _join(v)
    return d


def _join(lines: list[str]) -> str:
    """Re-flow PDF lines into paragraphs (blank line = paragraph break)."""
    paras, cur = [], []
    for ln in lines:
        if not ln:
            if cur:
                paras.append(" ".join(cur))
                cur = []
        else:
            cur.append(ln)
    if cur:
        paras.append(" ".join(cur))
    return "\n".join(p.strip() for p in paras if p.strip())


def sentences(text: str) -> list[str]:
    out = []
    for para in text.split("\n"):
        out += [s.strip() for s in _SENT.split(para) if s.strip()]
    return out


def clean_input(complaint: str, background: str) -> tuple[str, int, int]:
    """Leakage-safe model input: the complaint and the facts, without outcome-revealing sentences.

    "What happened" sets out the facts first and ends with the case's history at the Ombudsman: the investigator's
    view, who disagreed, any provisional decision. That history reveals the outcome, often in sentences that do not
    name it ("They thought the bank should refund..."), so the background is cut at the first sentence that
    mentions the investigator, an adjudicator, a provisional decision or the ombudsman, and every later sentence
    is dropped. Remaining outcome-revealing sentences are then removed one by one.
    Returns (text, n_sentences_kept, n_sentences_dropped)."""
    bg_sents = sentences(background)
    cut = next((i for i, s in enumerate(bg_sents) if _HISTORY.search(s)), len(bg_sents))
    dropped = len(bg_sents) - cut
    kept = []
    for s in sentences(complaint) + bg_sents[:cut]:
        if _LEAK.search(s):
            dropped += 1
        else:
            kept.append(s)
    return " ".join(kept), len(kept), dropped


_NOT = re.compile(r"\b(?:not|don't|dont|do not|won't|will not|cannot|can't|unable|decline|no reason)\b"
                  r"(?:\s+[\w']+){0,3}?\s+uphold|\bdon't I uphold\b|\b(?:is|are|was|be)\s+not\s+upheld|"
                  r"\bnot (?:be )?upholding\b", re.I)
_PART = re.compile(r"uphold[^.]{0,80}\b(in part|partly|partially)\b|\bpartly uphold", re.I)
_UP = re.compile(r"\b(?:I|I'm|I am|I've|I have)\s+(?:\w+\s+){0,3}uphold|\bupheld\b|\buphold (?:this|the|"
                 r"mr|mrs|ms|miss|mx|dr|their|his|her)\b", re.I)


def outcome_from_text(final: str) -> str | None:
    """Read the outcome from the 'My final decision' section: upheld / not upheld / partly upheld."""
    if not final:
        return None
    if _NOT.search(final):
        return "not upheld"
    if _PART.search(final):
        return "partly upheld"
    if _UP.search(final):
        return "upheld"
    return None


_REP = re.compile(r"\b(represent(ed|ative|s|ing)|claims management|CMC|solicitor|on (his|her|their) behalf|"
                  r"power of attorney|professional representative)\b", re.I)
_TITLE = re.compile(r"\b(Mr and Mrs|Mrs and Mr|Mr and Mr|Mrs and Mrs|Miss|Mrs|Mr|Ms|Mx|Dr|"
                    r"Mr [A-Z] and Mrs [A-Z])\b")


def complainant(complaint: str) -> str:
    """Complainant type from the opening sentence: joint, individual title, or a business."""
    s = complaint[:300]
    if re.search(r"\b(Ltd|Limited|LLP|PLC|plc|company|partnership|trust|charity|club|"
                 r"a business|sole trader)\b", s.split(" complain")[0] if " complain" in s else s[:80]):
        return "business"
    m = _TITLE.search(s)
    if not m:
        return "unknown"
    t = m.group(1)
    if " and " in t:
        return "joint"
    return {"Mr": "Mr", "Mrs": "Mrs/Ms/Miss", "Ms": "Mrs/Ms/Miss", "Miss": "Mrs/Ms/Miss"}.get(t, "other")


def parse(text: str) -> dict:
    """Everything the dataset needs from one decision's text."""
    d = split_sections(text)
    comp, bg = d.sections.get("complaint", ""), d.sections.get("background", "")
    model_text, kept, dropped = clean_input(comp, bg)
    return {
        "complaint": comp,
        "background": bg,
        "findings": d.sections.get("findings", ""),
        "final": d.sections.get("final", ""),
        "sections": ",".join(d.order),
        "has_provisional": "provisional" in d.sections or bool(re.search(r"provisional decision", text, re.I)),
        "text_outcome": outcome_from_text(d.sections.get("final", "")),
        "represented": bool(_REP.search(comp + " " + bg[:1500])),
        "complainant": complainant(comp),
        "model_text": model_text,
        "n_sent_kept": kept,
        "n_sent_dropped": dropped,
    }
