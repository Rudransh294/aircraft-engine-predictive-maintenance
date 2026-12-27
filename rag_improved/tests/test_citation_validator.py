"""
tests/test_citation_validator.py — Unit Tests for Deterministic Citation Handling
==================================================================================
Tests:
  1. E1..E8 evidence mapping & full metadata preservation (FAA + PDM)
  2. Deterministic inline resolution of single [E1] and multi [E1, E3] citations
  3. Detection of out-of-range E-IDs ([E0], [E9], [E12]) without silent removal/substitution
  4. Detection of hallucinated raw chunk IDs (e.g., off-by-1 pdm_00161 when pdm_00160/00162 retrieved)
  5. Safe resolution of valid raw chunk IDs present in evidence_map
  6. Prompt formatting & regeneration feedback message
"""

import os
import sys

import pytest

_TESTS = os.path.dirname(os.path.abspath(__file__))
_RAG = os.path.abspath(os.path.join(_TESTS, ".."))
sys.path.insert(0, _RAG)

from citation_validator import (
    build_evidence_map,
    build_regeneration_feedback,
    format_evidence_for_prompt,
    validate_and_resolve_citations,
)


SAMPLE_EVIDENCE = [
    {
        "chunk_id": "faa_01461",
        "source": "FAA-H-8083-32B (2023)",
        "chapter_number": 10,
        "chapter": "Engine Maintenance & Operation",
        "section": "Engine Pressure Ratio (EPR)",
        "subsection": "Engine Pressure Ratio (EPR)",
        "pages": "PDF 422 (Handbook 10-54)",
        "text": "EPR indicates the thrust developed by a turbofan engine.",
        "rerank_score": 8.2,
    },
    {
        "chunk_id": "pdm_00071",
        "source": "Remadna (2022-2023) - Deep Learning for Predictive Maintenance",
        "chapter_number": 2,
        "chapter": "Predictive Maintenance and PHM",
        "section": "II.5 Benchmarking datasets for System-Level Prognostics",
        "subsection": "II.5.1 C-MAPSS Turbofan Engine Dataset",
        "pages": "PDF 37 (Thesis 21)",
        "text": "Table II.2 lists the 21 C-MAPSS turbofan engine sensors.",
        "rerank_score": 7.4,
    },
]


def test_build_evidence_map_and_prompt_formatting():
    ev_map = build_evidence_map(SAMPLE_EVIDENCE)
    assert list(ev_map.keys()) == ["E1", "E2"]
    assert ev_map["E1"].chunk_id == "faa_01461"
    assert ev_map["E2"].subsection == "II.5.1 C-MAPSS Turbofan Engine Dataset"

    prompt_ctx = format_evidence_for_prompt(ev_map)
    assert "[E1]" in prompt_ctx and "[E2]" in prompt_ctx
    assert "FAA-H-8083-32B" in prompt_ctx
    assert "Remadna (2022-2023)" in prompt_ctx
    # Raw chunk IDs must NOT be exposed in E1..E8 headers so LLM cites E1..E8
    assert "faa_01461" not in prompt_ctx and "pdm_00071" not in prompt_ctx


def test_valid_single_and_multi_e_resolution():
    ev_map = build_evidence_map(SAMPLE_EVIDENCE)
    raw = "EPR indicates thrust [E1]. C-MAPSS lists 21 sensors [E2]. Combined synthesis [E1, E2]."
    res = validate_and_resolve_citations(raw, ev_map)

    assert res.valid is True
    assert res.status == "valid"
    assert res.invalid_citations == []
    assert res.cited_evidence_ids == ["E1", "E2"]
    assert "[faa_01461 | FAA-H-8083-32B (2023) | Engine Pressure Ratio (EPR) | PDF 422 (Handbook 10-54)]" in res.resolved_text
    assert "[pdm_00071 | Remadna (2022-2023) | II.5.1 C-MAPSS Turbofan Engine Dataset | PDF 37 (Thesis 21)]" in res.resolved_text
    assert "[E1]" not in res.resolved_text and "[E2]" not in res.resolved_text


def test_invalid_out_of_range_e_id_flagged_never_silently_dropped():
    ev_map = build_evidence_map(SAMPLE_EVIDENCE)
    raw = "EPR measures thrust [E1]. Torque limit is 500 in-lb [E9]."
    res = validate_and_resolve_citations(raw, ev_map, flag_invalid=True)

    assert res.valid is False
    assert res.status == "flagged_invalid"
    assert res.invalid_citations == ["E9"]
    assert res.cited_evidence_ids == ["E1"]
    assert "[INVALID CITATION: E9 — UNSUPPORTED CLAIM]" in res.resolved_text
    # Ensure claim text is preserved and flagged, not silently stripped or substituted
    assert "Torque limit is 500 in-lb" in res.resolved_text


def test_hallucinated_off_by_one_raw_chunk_id_caught_and_flagged():
    ev_map = build_evidence_map(SAMPLE_EVIDENCE)
    raw = "C-MAPSS has 21 sensors [pdm_00072] and EPR measures thrust [faa_01461]."
    res = validate_and_resolve_citations(raw, ev_map, flag_invalid=True)

    assert res.valid is False
    assert res.invalid_citations == ["pdm_00072"]
    assert res.cited_evidence_ids == ["E1"]  # valid faa_01461 resolved cleanly
    assert "[INVALID CITATION: pdm_00072 — UNSUPPORTED CLAIM]" in res.resolved_text
    assert "faa_01461" in res.resolved_text


def test_no_citations_status_and_regeneration_feedback():
    ev_map = build_evidence_map(SAMPLE_EVIDENCE)
    raw = "The retrieved passages do not contain information on PW1100G bolt torque."
    res = validate_and_resolve_citations(raw, ev_map)
    assert res.valid is True
    assert res.status == "no_citations"

    fb = build_regeneration_feedback(["E9", "pdm_00072"], ev_map)
    assert "E9" in fb and "pdm_00072" in fb and "E1, E2" in fb
