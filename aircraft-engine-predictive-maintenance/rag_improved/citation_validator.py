"""
citation_validator.py — Deterministic Evidence-ID Citation Mapping & Validation
===============================================================================
Assigns temporary evidence identifiers E1..Ek to retrieved passages, formats the
LLM context block using those IDs, validates every cited identifier in the LLM's
response, and resolves valid identifiers programmatically into either:
  - Compact numbered citations (`[1]`, `[2]`, ..., `citation_style="numbered"`)
    paired with structured source cards (full document name, section heading,
    page numbers, chunk ID, source type), OR
  - Full inline citations (`[chunk_id | source | section | page]`,
    `citation_style="full"`, default for backward compatibility).

Safety & Verification Guarantees:
  1. Never silently substitutes an unrelated citation for an invalid ID.
  2. Never silently strips an invalid citation from an unsupported claim.
  3. Explicitly flags any invalid/out-of-range/hallucinated citation so the
     caller can regenerate once or surface the flagged claim transparently.
  4. Prevents merged citation artifacts (e.g., `Saved Engine Contextpdm_00262`,
     `[Saved Engine Context][E2]`, `[Saved Engine Context, E2]`) by splitting
     mixed brackets and enforcing whitespace separation between distinct tags.
  5. Performs **claim-level evidence verification** beyond ID validity:
     - Checks sentence-level lexical/stem support against the actual cited
       passage(s), reporting supported vs. weakly-supported claim counts.
     - Enforces a strict **FAA Source-Type Attribution Guard**: detects and
       flags any claim attributing guidance to "FAA" / "FAA-H-8083-32B" when
       only non-FAA (`pdm_*`) passages are cited on that claim.
"""

from dataclasses import asdict, dataclass, field
import re
from typing import Any, Dict, List, Optional


@dataclass
class EvidenceEntry:
    evidence_id: str          # e.g. "E1" .. "E8"
    chunk_id: str             # e.g. "faa_01461" or "pdm_00071"
    source: str               # full document title
    source_type: str          # "FAA Maintenance Reference" | "PDM Research Thesis"
    chapter_number: Optional[int]
    chapter: Optional[str]
    section: Optional[str]
    subsection: Optional[str]
    page_citation: str
    text: str
    rerank_score: Optional[float] = None

    def short_source(self) -> str:
        if "FAA" in (self.source or "") or self.chunk_id.startswith("faa_"):
            return "FAA-H-8083-32B (2023)"
        if "Remadna" in (self.source or "") or self.chunk_id.startswith("pdm_"):
            return "Remadna (2022-2023)"
        return self.source or "Unknown Source"

    def is_faa_source(self) -> bool:
        return self.chunk_id.lower().startswith("faa_") or ("faa" in (self.source or "").lower())

    def inline_citation(self) -> str:
        loc = self.subsection if (self.subsection and self.subsection != self.section) else (self.section or self.chapter or "")
        parts = [self.chunk_id, self.short_source()]
        if loc:
            parts.append(loc)
        if self.page_citation and self.page_citation != "unknown":
            parts.append(self.page_citation)
        return "[" + " | ".join(parts) + "]"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CitationValidationResult:
    valid: bool
    resolved_text: str
    raw_text: str
    cited_evidence_ids: List[str] = field(default_factory=list)
    invalid_citations: List[str] = field(default_factory=list)
    resolved_citations: List[Dict[str, Any]] = field(default_factory=list)
    status: str = "valid"  # "valid" | "no_citations" | "invalid_needs_retry" | "flagged_invalid"
    citation_id_valid: bool = True
    citation_style: str = "full"
    citation_number_map: Dict[str, int] = field(default_factory=dict)  # e.g. {"E3": 1, "E1": 2}
    unresolved_temp_ids: List[str] = field(default_factory=list)
    merged_citation_artifacts: List[str] = field(default_factory=list)
    claim_support_assessment: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def summary_dict(self, regenerated: bool = False) -> Dict[str, Any]:
        return {
            "valid": self.valid,
            "citation_id_valid": self.citation_id_valid,
            "citation_style": self.citation_style,
            "citation_number_map": dict(self.citation_number_map),
            "status": self.status,
            "cited_evidence_ids": list(self.cited_evidence_ids),
            "invalid_citations": list(self.invalid_citations),
            "unresolved_temp_ids": list(self.unresolved_temp_ids),
            "merged_citation_artifacts": list(self.merged_citation_artifacts),
            "regenerated": bool(regenerated),
            "n_resolved": len(self.resolved_citations),
            "claim_support_assessment": dict(self.claim_support_assessment),
        }


def _get_field(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def build_evidence_map(evidence_list: List[Any]) -> Dict[str, EvidenceEntry]:
    """
    Assign temporary identifiers E1..Ek to retrieved chunks (accepts either
    EvidenceChunk dataclass instances or raw retriever result dicts).
    """
    ev_map: Dict[str, EvidenceEntry] = {}
    for idx, item in enumerate(evidence_list, 1):
        eid = f"E{idx}"
        cid = str(_get_field(item, "chunk_id", ""))
        source = str(_get_field(item, "source", "") or "")
        if not source:
            source = (
                "Remadna (2022-2023) - Deep Learning for Predictive Maintenance"
                if cid.startswith("pdm_")
                else "FAA-H-8083-32B (2023)"
            )
        src_type = (
            "PDM Research Thesis (Academic Study)"
            if cid.startswith("pdm_") or "Remadna" in source
            else "FAA Maintenance Reference (FAA-H-8083-32B)"
        )
        scores = _get_field(item, "scores", None)
        rerank_score = (
            scores.get("rerank_score") if isinstance(scores, dict) else _get_field(item, "rerank_score", None)
        )
        section = _get_field(item, "section", None)
        subsection = _get_field(item, "subsection", None) or section
        pages = _get_field(item, "page_citation", None) or _get_field(item, "pages", "unknown")

        ev_map[eid] = EvidenceEntry(
            evidence_id=eid,
            chunk_id=cid,
            source=source,
            source_type=src_type,
            chapter_number=_get_field(item, "chapter_number", None),
            chapter=_get_field(item, "chapter", None),
            section=section,
            subsection=subsection,
            page_citation=str(pages),
            text=str(_get_field(item, "text", "") or "").strip(),
            rerank_score=rerank_score,
        )
    return ev_map


def format_evidence_for_prompt(ev_map: Dict[str, EvidenceEntry]) -> str:
    """Format retrieved passages labeled strictly with [E1]..[Ek] and explicit FAA vs PDM source tags."""
    blocks = []
    for eid, entry in ev_map.items():
        ch_str = f"Chapter {entry.chapter_number}: {entry.chapter}" if entry.chapter_number is not None else (entry.chapter or "")
        sub_part = f" | Subsection: {entry.subsection}" if (entry.subsection and entry.subsection != entry.section) else ""
        src_tag = "FAA SOURCE" if entry.is_faa_source() else "PDM RESEARCH SOURCE (NOT FAA)"
        header = (
            f"[{eid}] [{src_tag}] Source: {entry.source} ({entry.source_type}) | "
            f"{ch_str} | Section: {entry.section}{sub_part} | Pages: {entry.page_citation}"
        )
        blocks.append(f"{header}\n{entry.text}")
    return "\n\n---\n\n".join(blocks)


# Known non-KB context tag prefixes that LLMs sometimes merge with [E#] inside a single bracket
_MIXED_CONTEXT_BRACKET_RE = re.compile(
    r"\[(\s*(?:Saved Engine Context|Custom Engine Context|TCN Telemetry|Uploaded PDF:[^,;\]]+|Verified Correction[^,;\]]*)"
    r"\s*(?:[,;|/+&]|\band\b)\s*[^\]]*?(?:\bE\d+\b|\b(?:faa|pdm)_\d{5}\b)[^\]]*)\]",
    flags=re.IGNORECASE,
)
# Glued context text + chunk/E-id without brackets/spaces (e.g. "Saved Engine Contextpdm_00262")
_GLUED_CONTEXT_CHUNK_RE = re.compile(
    r"\b(Saved Engine Context|Custom Engine Context|TCN Telemetry)\s*((?:faa|pdm)_\d{5}|E\d+)\b",
    flags=re.IGNORECASE,
)
# Matches bracketed groups containing E-IDs like [E1], [E1, E3], [E1; E2], [E12]
_BRACKET_E_RE = re.compile(r"\[(\s*E\d+(?:\s*[,;/]\s*E\d+)*\s*)\]", flags=re.IGNORECASE)
# Matches parenthesized temporary evidence IDs like (E1) or (E1, E2)
_PAREN_E_RE = re.compile(r"\((\s*E\d+(?:\s*[,;/]\s*E\d+)*\s*)\)", flags=re.IGNORECASE)
# Matches raw chunk IDs if the model accidentally emits faa_00123 / pdm_00071 instead of E1..E8
_RAW_CHUNK_RE = re.compile(r"\[([^\]]*\b(?:faa|pdm)_\d{5}\b[^\]]*)\]", flags=re.IGNORECASE)
_ANY_CHUNK_ID_RE = re.compile(r"\b((?:faa|pdm)_\d{5})\b", flags=re.IGNORECASE)
# Matches numbered citations like [1], [2]
_NUMBERED_CITE_RE = re.compile(r"\[(\d{1,2})\]")
# Matches standalone E-tags like E1, E0, E99
_SINGLE_E_TOKEN_RE = re.compile(r"\bE\d+\b", flags=re.IGNORECASE)
_MERGED_ARTIFACT_RE = re.compile(
    r"(\]\[|(?:Saved Engine Context|Custom Engine Context|TCN Telemetry)(?:faa|pdm)_\d{5}|"
    r"(?:Saved Engine Context|Custom Engine Context|TCN Telemetry)E\d+\b|"
    r"(?:Saved Engine Context|Custom Engine Context|TCN Telemetry)\[\d{1,2}\])",
    flags=re.IGNORECASE,
)

# FAA attribution detection (positive attribution vs explicit negative disclaimers)
_FAA_POSITIVE_ATTRIB_RE = re.compile(
    r"\b(?:faa[\-\s]h[\-\s]8083|faa\s+(?:guidance|handbook|maintenance\s+guidance|maintenance\s+reference|"
    r"inspection|checks?|recommends?|states?|requires?|notes?|describes?|emphasizes?|advises?|principles?)|"
    r"per\s+(?:the\s+)?faa|according\s+to\s+(?:the\s+)?faa)\b",
    flags=re.IGNORECASE,
)
_FAA_NEGATIVE_DISCLAIMER_RE = re.compile(
    r"\b(?:not\s+(?:an?\s+)?(?:certified\s+)?faa|neither\s+(?:the\s+)?faa|does\s+not\s+(?:define|specify|provide)\s+faa|"
    r"no\s+faa|non[\-\s]faa|outside\s+faa|not\s+certified|not\s+for\s+faa|distinct\s+from\s+faa)\b",
    flags=re.IGNORECASE,
)

_STOPWORDS = {
    "the", "and", "for", "that", "with", "this", "from", "are", "was", "were", "have", "has",
    "had", "not", "but", "can", "will", "should", "may", "might", "could", "would", "into",
    "about", "which", "when", "where", "their", "there", "these", "those", "such", "also",
    "more", "most", "than", "then", "only", "used", "using", "based", "between", "through",
    "during", "after", "before", "under", "over", "each", "other", "both", "some", "been",
    "being", "does", "while", "what", "how", "why", "your", "our", "its", "engine", "aero",
    "note", "data", "system", "model", "saved", "context", "cycle", "cycles", "current",
}


def _split_mixed_context_brackets(text: str) -> str:
    """
    Separate merged citations such as `[Saved Engine Context, E2]` or
    `Saved Engine Contextpdm_00262` into distinct brackets:
    `[Saved Engine Context] [E2]` / `[Saved Engine Context] [pdm_00262]`.
    """
    def _fix_glued(m: re.Match) -> str:
        ctx_lbl = m.group(1).strip()
        tok = m.group(2).strip()
        return f"[{ctx_lbl}] [{tok}]"

    out = _GLUED_CONTEXT_CHUNK_RE.sub(_fix_glued, text)

    def _split_mixed(m: re.Match) -> str:
        inner = m.group(1)
        e_tokens = [t.upper() for t in _SINGLE_E_TOKEN_RE.findall(inner)]
        c_tokens = [t.lower() for t in _ANY_CHUNK_ID_RE.findall(inner)]
        ctx_match = re.match(
            r"\s*(Saved Engine Context|Custom Engine Context|TCN Telemetry|Uploaded PDF:[^,;|/+&]+|Verified Correction[^,;|/+&]*)",
            inner,
            flags=re.IGNORECASE,
        )
        parts: List[str] = []
        if ctx_match:
            parts.append(f"[{ctx_match.group(1).strip()}]")
        for et in e_tokens:
            parts.append(f"[{et}]")
        for ct in c_tokens:
            parts.append(f"[{ct}]")
        return " ".join(parts) if parts else m.group(0)

    out = _MIXED_CONTEXT_BRACKET_RE.sub(_split_mixed, out)
    return out


def _normalize_citation_spacing(text: str) -> str:
    """
    Guarantee readable spacing around resolved citation brackets so two adjacent
    citations never merge visually or in plain text (e.g., `][` -> `] [`).
    """
    out = re.sub(r"\]\[", "] [", text)
    out = re.sub(
        r"([A-Za-z0-9)%])(\[(?:(?:faa|pdm)_\d{5}|Saved Engine Context|Custom Engine Context|TCN Telemetry|Uploaded PDF:|Verified Correction|INVALID CITATION:|\d{1,2}\]))",
        r"\1 \2",
        out,
    )
    out = re.sub(
        r"(\[(?:(?:faa|pdm)_\d{5}[^\]]*|Saved Engine Context|Custom Engine Context|TCN Telemetry|Uploaded PDF:[^\]]+|Verified Correction[^\]]*|INVALID CITATION:[^\]]+|\d{1,2})\])([A-Za-z0-9])",
        r"\1 \2",
        out,
    )
    return out


def _content_tokens_and_stems(text: str) -> tuple:
    raw = [w for w in re.findall(r"[a-z0-9]{3,}", (text or "").lower()) if w not in _STOPWORDS]
    toks = set(raw)
    stems = {w[:5] if len(w) >= 5 else w for w in raw}
    return toks, stems


def _assess_claim_support(
    resolved_text: str,
    ev_map: Dict[str, EvidenceEntry],
    citation_id_valid: bool,
    citation_style: str = "full",
    citation_number_map: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    """
    Claim-level evidence verification beyond citation ID existence:
      1. Evaluates each sentence/row carrying external citations against the
         actual cited passage text(s) via exact-token + stem coverage.
      2. Enforces the FAA Source-Type Guard: flags any sentence positively
         labeling guidance as FAA when only non-FAA (PDM) passages are cited.
      3. Transparently reports verification method and limitations (deterministic
         lexical + source-type verification — NOT full neural NLI entailment).
    """
    num_to_entry: Dict[int, EvidenceEntry] = {}
    if citation_number_map:
        for eid, num in citation_number_map.items():
            if eid in ev_map:
                num_to_entry[num] = ev_map[eid]

    cid_to_entry: Dict[str, EvidenceEntry] = {
        e.chunk_id.lower(): e for e in ev_map.values()
    }
    entry_index: Dict[str, tuple] = {}
    for entry in ev_map.values():
        combined_src = f"{entry.section or ''} {entry.subsection or ''} {entry.text or ''}"
        entry_index[entry.chunk_id.lower()] = _content_tokens_and_stems(combined_src)

    # Split into sentences or markdown table rows / bullets cleanly
    units = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", resolved_text) if s.strip()]
    checked = 0
    supported_count = 0
    weak_claims: List[Dict[str, Any]] = []
    faa_misattributions: List[Dict[str, Any]] = []
    overlaps: List[float] = []

    for unit in units:
        cited_entries: List[EvidenceEntry] = []
        seen_cids = set()

        if citation_style == "numbered":
            for num_s in _NUMBERED_CITE_RE.findall(unit):
                ent = num_to_entry.get(int(num_s))
                if ent and ent.chunk_id.lower() not in seen_cids:
                    seen_cids.add(ent.chunk_id.lower())
                    cited_entries.append(ent)

        for cid in _ANY_CHUNK_ID_RE.findall(unit):
            ent = cid_to_entry.get(cid.lower())
            if ent and ent.chunk_id.lower() not in seen_cids:
                seen_cids.add(ent.chunk_id.lower())
                cited_entries.append(ent)

        if not cited_entries:
            continue

        claim_body = re.sub(r"\[[^\]]+\]", " ", unit)
        claim_toks, claim_stems = _content_tokens_and_stems(claim_body)
        if len(claim_toks) < 3:
            continue

        checked += 1
        union_toks: set = set()
        union_stems: set = set()
        for ent in cited_entries:
            t_set, s_set = entry_index[ent.chunk_id.lower()]
            union_toks |= t_set
            union_stems |= s_set

        tok_hits = len(claim_toks & union_toks)
        stem_hits = len(claim_stems & union_stems)
        lex_ratio = tok_hits / max(1, len(claim_toks))
        stem_ratio = stem_hits / max(1, len(claim_stems))
        best_ratio = max(lex_ratio, stem_ratio)
        overlaps.append(round(best_ratio, 3))

        # FAA Source-Type Guard: check if sentence attributes facts to FAA while citing ONLY PDM chunks
        has_faa_pos = bool(_FAA_POSITIVE_ATTRIB_RE.search(claim_body)) and not bool(_FAA_NEGATIVE_DISCLAIMER_RE.search(claim_body))
        has_any_faa_cite = any(ent.is_faa_source() for ent in cited_entries)
        faa_violation = has_faa_pos and (not has_any_faa_cite)
        if faa_violation:
            faa_misattributions.append({
                "claim_excerpt": claim_body.strip()[:220],
                "cited_chunks": [e.chunk_id for e in cited_entries],
                "issue": "Claim labels information as FAA guidance while citing only non-FAA (PDM research) passage(s).",
            })

        is_supported = (best_ratio >= 0.20 or stem_hits >= 2) and (not faa_violation)
        if is_supported:
            supported_count += 1
        else:
            weak_claims.append({
                "claim_excerpt": claim_body.strip()[:200],
                "cited_chunks": [e.chunk_id for e in cited_entries],
                "overlap_score": round(best_ratio, 3),
                "faa_misattribution": faa_violation,
            })

    support_rate = round(supported_count / checked, 4) if checked > 0 else None
    return {
        "citation_id_valid": bool(citation_id_valid),
        "claim_level_verified": bool(checked > 0 and len(faa_misattributions) == 0 and len(weak_claims) == 0) if checked > 0 else False,
        "verification_scope": "citation_id_and_claim_lexical_source_verifier",
        "verification_method": "deterministic_lexical_stem_and_faa_source_type_guard",
        "sentences_with_kb_citations_checked": checked,
        "supported_claim_count": supported_count,
        "weak_support_claim_count": len(weak_claims),
        "claim_support_rate": support_rate,
        "avg_lexical_overlap_heuristic": round(sum(overlaps) / len(overlaps), 3) if overlaps else None,
        "low_lexical_overlap_sentences": len(weak_claims),
        "faa_misattribution_flags": faa_misattributions,
        "has_faa_misattribution": len(faa_misattributions) > 0,
        "weak_support_claims": weak_claims[:5],
        "note": (
            "Verifies both citation ID existence in Top-K context AND sentence-level "
            "lexical/stem support + FAA vs. PDM source-type alignment (not full neural NLI entailment)."
        ),
    }


def validate_and_resolve_citations(
    raw_text: str,
    ev_map: Dict[str, EvidenceEntry],
    flag_invalid: bool = True,
    citation_style: str = "full",
) -> CitationValidationResult:
    """
    Validate all citations in `raw_text` against `ev_map` and resolve valid
    [E1]..[Ek] tags into either:
      - `citation_style="full"` (default): `[chunk_id | source | section | page]`
      - `citation_style="numbered"`: compact `[1]`, `[2]`, ... mapped 1-to-1
        to expandable source cards in `resolved_citations`.
    """
    if citation_style not in ("full", "numbered"):
        raise ValueError(f"Unsupported citation_style '{citation_style}'. Use 'full' or 'numbered'.")

    valid_chunk_to_eid = {entry.chunk_id.lower(): eid for eid, entry in ev_map.items()}
    cited_eids: List[str] = []
    invalid_tokens: List[str] = []
    citation_number_map: Dict[str, int] = {}

    def _record_valid(eid: str) -> int:
        if eid not in cited_eids:
            cited_eids.append(eid)
        if eid not in citation_number_map:
            citation_number_map[eid] = len(citation_number_map) + 1
        return citation_number_map[eid]

    def _format_valid(eid: str) -> str:
        num = _record_valid(eid)
        if citation_style == "numbered":
            return f"[{num}]"
        return ev_map[eid].inline_citation()

    def _record_invalid(tok: str):
        if tok not in invalid_tokens:
            invalid_tokens.append(tok)

    # Step 0: Split mixed/glued citations before E-ID resolution
    prepared = _split_mixed_context_brackets(raw_text or "")

    # Step 0b: Catch bare numeric citations like `[1]` or `[8]` emitted directly by the LLM
    # (e.g. mimicking numbered badges from prior turns instead of citing `[E1]`..`[E8]`)
    def _flag_bare_numeric(match: re.Match) -> str:
        num_str = match.group(1)
        tok = f"[{num_str}]"
        _record_invalid(tok)
        if flag_invalid:
            return f"[INVALID CITATION: {tok} — USE E1..E{len(ev_map)}]"
        return tok

    if ev_map:
        prepared = re.sub(r"(?<!\w)\[(\d{1,2})\](?!\()", _flag_bare_numeric, prepared)

    # Step 1: Resolve bracketed [E1], [E1, E3] citations
    def _replace_e_bracket(match: re.Match) -> str:
        inner = match.group(1)
        tokens = [t.upper() for t in _SINGLE_E_TOKEN_RE.findall(inner)]
        out_parts = []
        for tok in tokens:
            if tok in ev_map:
                out_parts.append(_format_valid(tok))
            else:
                _record_invalid(tok)
                if flag_invalid:
                    out_parts.append(f"[INVALID CITATION: {tok} — UNSUPPORTED CLAIM]")
                else:
                    out_parts.append(f"[{tok}]")
        return " ".join(out_parts)

    resolved = _BRACKET_E_RE.sub(_replace_e_bracket, prepared)
    resolved = _PAREN_E_RE.sub(_replace_e_bracket, resolved)

    # Step 2: Check any raw faa_xxxxx / pdm_xxxxx IDs that the LLM emitted directly
    resolved_inline_set = {entry.inline_citation() for entry in ev_map.values()}

    def _check_raw_bracket(match: re.Match) -> str:
        full_tok = match.group(0)
        if full_tok in resolved_inline_set:
            return full_tok
        ids_inside = [x.lower() for x in _ANY_CHUNK_ID_RE.findall(full_tok)]
        out_parts = []
        for cid in ids_inside:
            if cid in valid_chunk_to_eid:
                eid = valid_chunk_to_eid[cid]
                out_parts.append(_format_valid(eid))
            else:
                _record_invalid(cid)
                if flag_invalid:
                    out_parts.append(f"[INVALID CITATION: {cid} — UNSUPPORTED CLAIM]")
                else:
                    out_parts.append(f"[{cid}]")
        return " ".join(out_parts) if out_parts else full_tok

    resolved = _RAW_CHUNK_RE.sub(_check_raw_bracket, resolved)

    for cid in _ANY_CHUNK_ID_RE.findall(resolved):
        cid_l = cid.lower()
        if cid_l not in valid_chunk_to_eid:
            if f"INVALID CITATION: {cid}" not in resolved and f"INVALID CITATION: {cid_l}" not in resolved:
                _record_invalid(cid_l)
                if flag_invalid:
                    resolved = resolved.replace(cid, f"[INVALID CITATION: {cid} — UNSUPPORTED CLAIM]")

    # Step 3: Normalize spacing between adjacent citations so nothing merges visually
    resolved = _normalize_citation_spacing(resolved)

    # Step 4: Post-resolution audits (unresolved temp IDs & merged artifacts)
    scrubbed_for_audit = re.sub(r"\[INVALID CITATION:[^\]]+\]", "", resolved)
    unresolved_temp_ids = [
        t.upper()
        for m in (_BRACKET_E_RE.findall(scrubbed_for_audit) + _PAREN_E_RE.findall(scrubbed_for_audit))
        for t in _SINGLE_E_TOKEN_RE.findall(m)
    ]
    merged_artifacts = _MERGED_ARTIFACT_RE.findall(resolved)

    resolved_citations = [
        {**ev_map[eid].to_dict(), "citation_number": citation_number_map[eid]}
        for eid in cited_eids
    ]
    is_valid = (len(invalid_tokens) == 0) and (len(unresolved_temp_ids) == 0)
    if not is_valid:
        status = "flagged_invalid" if flag_invalid else "invalid_needs_retry"
    elif len(cited_eids) == 0:
        status = "no_citations"
    else:
        status = "valid"

    claim_support = _assess_claim_support(
        resolved,
        ev_map,
        citation_id_valid=is_valid,
        citation_style=citation_style,
        citation_number_map=citation_number_map,
    )

    return CitationValidationResult(
        valid=is_valid,
        resolved_text=resolved,
        raw_text=raw_text,
        cited_evidence_ids=cited_eids,
        invalid_citations=invalid_tokens,
        resolved_citations=resolved_citations,
        status=status,
        citation_id_valid=is_valid,
        citation_style=citation_style,
        citation_number_map=citation_number_map,
        unresolved_temp_ids=unresolved_temp_ids,
        merged_citation_artifacts=merged_artifacts,
        claim_support_assessment=claim_support,
    )


def build_regeneration_feedback(
    invalid_citations: List[str],
    ev_map: Dict[str, EvidenceEntry],
    faa_misattribution_flags: Optional[List[Dict[str, Any]]] = None,
) -> str:
    valid_ids = ", ".join(ev_map.keys())
    faa_ids = [eid for eid, e in ev_map.items() if e.is_faa_source()]
    pdm_ids = [eid for eid, e in ev_map.items() if not e.is_faa_source()]
    parts: List[str] = ["CORRECTION REQUIRED:"]
    if invalid_citations:
        inv_str = ", ".join(invalid_citations)
        parts.append(
            f"Your previous response cited invalid or non-existent evidence identifier(s): {inv_str}. "
            f"You MUST ONLY cite valid identifiers from [{valid_ids}]."
        )
    if faa_misattribution_flags:
        parts.append(
            f"Your previous response attributed information to FAA guidance while citing ONLY PDM research passage(s). "
            f"ONLY [{', '.join(faa_ids) if faa_ids else 'NONE'}] are FAA-H-8083-32B passages; "
            f"[{', '.join(pdm_ids)}] are Remadna (2022-2023) academic PDM thesis passages and MUST NOT be labeled as FAA guidance."
        )
    parts.append(
        "Keep `[Saved Engine Context]` and `[E#]` in separate brackets with a space between them, "
        "and regenerate the complete grounded response."
    )
    return " ".join(parts)
