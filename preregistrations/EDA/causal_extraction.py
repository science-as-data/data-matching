"""Regex-based causal-triple extractor.

This is a **v0** — surface-level, lexical, no syntactic parsing. The
goal is a coarse but consistent representation of "what causes what"
that we can compare across a prereg and its matched paper.

API
---
    from causal_extraction import extract_causal_graph

    nodes, edges = extract_causal_graph(text)
    # nodes : set[str]              -- normalised noun-phrase strings
    # edges : set[tuple[str, str]]  -- (cause, effect) directed pairs

Pipeline per text
-----------------
1. Split into sentences (regex on period/newline).
2. For each sentence, try a small set of causal-pattern regexes:
       <NP1> {causes,leads to,increases,reduces,affects,...} <NP2>
       effect of <NP1> on <NP2>
       <NP1> is associated with <NP2>
       <NP1> mediates / moderates <NP2>
       due to <NP1>, <NP2>
3. For each match, normalise the two spans:
       - lowercase
       - tokenise on non-alphanum
       - drop stopwords + numbers + ≤2-char tokens
       - keep the tail 1–3 tokens (≈ head noun)
4. Drop self-loops, drop nodes that are too short or too generic.
5. Return the deduped node set + directed-edge set.

Known weaknesses (documented up front because the user asked for it):
  - No coreference: "the treatment" never gets resolved to "tax-audit
    notifications".
  - No negation handling: "X did not cause Y" still produces (X, Y).
  - No multi-sentence dependencies.
  - Adjectives in head NPs are kept ("political trust" ≠ "trust").
"""

from __future__ import annotations

import re
from collections.abc import Iterable


# Stopwords we never want to see as a node head.
STOP = {
    "the", "a", "an", "of", "in", "on", "to", "by", "is", "are", "was",
    "were", "be", "as", "it", "its", "this", "that", "these", "those",
    "we", "our", "their", "they", "them", "his", "her", "he", "she",
    "and", "or", "for", "with", "without", "into", "from", "about",
    "than", "but", "so", "if", "then", "when", "where", "what", "why",
    "how", "which", "who", "whom", "whose",
    "all", "any", "each", "every", "some", "more", "less", "most",
    "least", "much", "many", "few", "several",
    "study", "studies", "research", "experiment", "experiments",
    "result", "results", "finding", "findings", "data", "analysis",
    "analyses", "model", "models", "test", "tests", "effect",
    "effects", "impact", "impacts", "outcome", "outcomes",
    "approach", "approaches", "method", "methods", "evidence",
    "literature", "paper", "papers", "article", "articles",
    "hypothesis", "hypotheses", "prediction", "predictions",
    "level", "levels", "rate", "rates", "value", "values",
    "amount", "amounts", "size", "sizes", "type", "types",
    "way", "ways", "case", "cases", "kind", "kinds", "thing",
    "things", "factor", "factors", "variable", "variables",
    "condition", "conditions", "participant", "participants",
    "subject", "subjects", "people", "person", "individual",
    "individuals", "respondent", "respondents", "group", "groups",
}

# Punctuation chunks we want to break on inside a head-NP candidate.
SPLIT_INSIDE_NP = re.compile(r"[,;:\.\?\!\(\)\[\]/\\]")

# A causal-claim regex returns groups (lhs, rhs) where lhs causes rhs.
# Some patterns are reversed (e.g. "Y due to X"); they're tagged below.
_VERBS = (
    r"cause[sd]?|leads? to|led to|drives?|drove|driving|"
    r"increases?|decreases?|reduces?|reduced|reducing|"
    r"raise[sd]?|lowers?|lowered|boosts?|boosted|"
    r"improves?|improved|enhances?|enhanced|"
    r"weakens?|weakened|hurts?|hurt|harms?|harmed|"
    r"predicts?|predicted|forecasts?|forecasted|"
    r"affects?|affected|impacts?|impacted|"
    r"influences?|influenced|shapes?|shaped|"
    r"mediates?|mediated|moderates?|moderated|"
    r"explains?|explained|accounts? for|"
    r"contributes? to|contributed to|gives? rise to"
)

# NP capture: any non-terminator chars (no commas, no end-of-sentence
# punctuation). Greedy bounded length keeps the match within a single
# clause.
_NP = r"([^.\?\!,;\n]{4,80})"

PATTERNS: list[tuple[re.Pattern, bool]] = [
    # X <verb> Y    (LHS causes RHS)
    (re.compile(
        rf"\b{_NP}\s+(?:{_VERBS})\s+{_NP}\b",
        re.IGNORECASE,
    ), False),
    # effect / impact / influence of X on Y  (optional preceding
    # qualifier like "no effect of X on Y")
    (re.compile(
        r"\b(?:no\s+|positive\s+|negative\s+|null\s+|main\s+|"
        r"causal\s+|significant\s+)*"
        r"(?:effect|effects|impact|impacts|influence|influences|"
        r"role|consequence|consequences)\s+of\s+"
        rf"{_NP}\s+on\s+{_NP}\b",
        re.IGNORECASE,
    ), False),
    # X is/are associated with Y
    (re.compile(
        rf"\b{_NP}\s+(?:is|are|were|was)\s+associated\s+with\s+{_NP}\b",
        re.IGNORECASE,
    ), False),
    # Y due to X  (cause is on the RHS, so swap=True)
    (re.compile(
        rf"\b{_NP}\s+due\s+to\s+{_NP}\b",
        re.IGNORECASE,
    ), True),
    # Y as a result of X
    (re.compile(
        rf"\b{_NP}\s+as\s+a\s+result\s+of\s+{_NP}\b",
        re.IGNORECASE,
    ), True),
]


SENT_SPLIT = re.compile(r"(?<=[\.\!\?])\s+|\n+")

_WORD_RE = re.compile(r"[A-Za-z][A-Za-z\-']+")
_PLURAL_RE = re.compile(r"(?<=\w)s$")


def _normalize_head(span: str, max_tokens: int = 3) -> str:
    """Reduce a free-text span to a normalised head-NP string."""
    if not span:
        return ""
    # If the span contains an internal split point, keep only the last chunk
    # (heuristic — the head of the NP usually comes at the end in English).
    span = SPLIT_INSIDE_NP.split(span)[-1]
    toks = [t.lower() for t in _WORD_RE.findall(span)]
    # Drop stopwords and very-short tokens.
    toks = [t for t in toks if t not in STOP and len(t) > 2]
    if not toks:
        return ""
    # Light depluralisation: trim trailing 's' on words > 4 chars.
    toks = [
        (t[:-1] if len(t) > 4 and t.endswith("s")
              and not t.endswith("ss") else t)
        for t in toks
    ]
    # Keep the last max_tokens (head + immediate modifiers).
    toks = toks[-max_tokens:]
    head = " ".join(toks).strip()
    # Reject single-token nodes that are too generic.
    if len(head) < 4:
        return ""
    return head


def _iter_sentences(text: str) -> Iterable[str]:
    if not text:
        return
    for s in SENT_SPLIT.split(text):
        s = s.strip()
        if 10 <= len(s) <= 400:
            yield s


def extract_causal_graph(
    text: str,
) -> tuple[set[str], set[tuple[str, str]]]:
    """Run the v0 causal extractor and return (nodes, directed_edges)."""
    nodes: set[str] = set()
    edges: set[tuple[str, str]] = set()
    if not text:
        return nodes, edges

    for sent in _iter_sentences(text):
        for pat, swap in PATTERNS:
            for m in pat.finditer(sent):
                lhs, rhs = m.group(1), m.group(2)
                if swap:
                    lhs, rhs = rhs, lhs
                a = _normalize_head(lhs)
                b = _normalize_head(rhs)
                if not a or not b or a == b:
                    continue
                nodes.add(a)
                nodes.add(b)
                edges.add((a, b))
    return nodes, edges


# ---------------------------------------------------------------------------
# Quick self-test (run as: python causal_extraction.py)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    samples = [
        "We hypothesize that information about audit risk increases tax "
        "compliance among small firms.",
        "The treatment had no effect of the audit-letter intervention on "
        "value-added tax collection.",
        "Anxiety predicts depression among teenagers; this effect is "
        "mediated by sleep quality.",
        "Trust in government is associated with vaccine acceptance.",
        "Voter turnout decreased due to the new ID law.",
    ]
    for s in samples:
        n, e = extract_causal_graph(s)
        print(f"\n> {s}")
        print(f"  nodes: {sorted(n)}")
        print(f"  edges: {sorted(e)}")
