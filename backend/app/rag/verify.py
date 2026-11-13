"""Post-hoc verification of generated text against the evidence it cites.

For every sentence: (1) citation IDs must exist in the evidence set given to the
model; (2) the sentence must be semantically close to at least one cited passage
(bge-small cosine). Thresholds were set by inspection and are a heuristic - the
check catches missing or mismatched citations, it cannot prove a claim is true.
"""

from __future__ import annotations

import re

from app.rag.embed import embed
from app.schemas.evidence import ClaimCheck, EvidenceItem, Verification

CITE = re.compile(r"\[((?:IMG|LIT|GDL|VLM|FDA)-\d+(?:\s*[,;]\s*(?:IMG|LIT|GDL|VLM|FDA)-\d+)*)\]")
SUPPORTED = 0.68
WEAK = 0.55
META = re.compile(
    r"(consult|clinician|healthcare (professional|provider)|medical professional|not a substitute|decision[- ]support|"
    r"insufficient|not (enough|sufficient)|no (relevant )?evidence|cannot (determine|confirm|provide)|"
    r"not (address|cover|discuss)|beyond the (scope|provided)|should be (reviewed|confirmed)|qualified|"
    r"specialist evaluation|seek (immediate|urgent|medical))",
    re.I,
)
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[*])")


def sentences(markdown: str) -> list[str]:
    out = []
    for line in markdown.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or set(line) <= set("-*_|: "):
            continue
        line = re.sub(r"^([-*]|\d+\.)\s+", "", line).strip("* ")
        for s in _SENT.split(line):
            s = s.strip()
            if len(re.sub(CITE, "", s).strip()) >= 12:
                out.append(s)
    return out


def verify(text: str, evidence: list[EvidenceItem], passages: dict[str, str]) -> Verification:
    ids = {e.id for e in evidence}
    by_id = {e.id: e for e in evidence}
    sents = sentences(text)
    plain = [CITE.sub("", s).strip() for s in sents]
    cited_sets = []
    for s in sents:
        cited = []
        for group in CITE.findall(s):
            cited.extend(x.strip() for x in re.split(r"[,;]", group))
        cited_sets.append(list(dict.fromkeys(cited)))
    needed = sorted({c for cs in cited_sets for c in cs if c in ids})
    vec_s = embed(plain) if plain else None
    vec_p = (
        dict(
            zip(
                needed,
                embed([passages.get(c) or by_id[c].excerpt or by_id[c].title for c in needed]),
                strict=True,
            )
        )
        if needed
        else {}
    )
    claims = []
    for i, (s, cited) in enumerate(zip(plain, cited_sets, strict=True)):
        valid = [c for c in cited if c in ids]
        invalid = [c for c in cited if c not in ids]
        if not valid:
            support = "not_required" if META.search(s) else "unsupported"
            claims.append(ClaimCheck(text=s, cited=cited, invalid_citations=invalid, support=support))
            continue
        sims = [float(vec_s[i] @ vec_p[c]) for c in valid]
        best = max(sims)
        # image evidence is a short structured statement: accept lexical match of the finding label
        lexical = any(
            by_id[c].kind in ("image", "unverified") and _label_overlap(s, by_id[c].title) for c in valid
        )
        if best >= SUPPORTED or lexical:
            support = "supported"
        elif best >= WEAK:
            support = "weak"
        else:
            support = "unsupported"
        claims.append(
            ClaimCheck(
                text=s, cited=valid, invalid_citations=invalid, support=support, similarity=round(best, 3)
            )
        )
    v = Verification(claims=claims)
    v.supported = sum(c.support == "supported" for c in claims)
    v.weak = sum(c.support == "weak" for c in claims)
    v.unsupported = sum(c.support == "unsupported" for c in claims)
    return v


def _label_overlap(sentence: str, title: str) -> bool:
    label = re.sub(r"\(.*?\)|score.*$|-.*$", "", title).strip().lower()
    words = [w for w in re.findall(r"[a-z]{4,}", label)]
    return bool(words) and all(w in sentence.lower() for w in words[:2])
