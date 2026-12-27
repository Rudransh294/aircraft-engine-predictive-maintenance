"""
tests/test_improved_retrieval.py — Automated tests for improved RAG pipeline
=============================================================================
Covers:
  1. Chunk integrity (token limits, metadata, deduplication)
  2. FAISS index alignment and properties
  3. Retriever initialization and input validation
  4. Result structure across all modes
  5. BM25 + RRF + reranker pipeline correctness
  6. Relevance spot-checks including the FOD question
  7. Diagnostic mode output

Run:
    cd "/Users/rudranshsharma/Desktop/aero engine"
    python -m pytest rag_improved/tests/test_improved_retrieval.py -v
"""

import os
import sys
import json
import math
import re

import numpy as np
import faiss
import pytest

# ── Path setup ────────────────────────────────────────────────────────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
_RAG_IMPROVED = os.path.abspath(os.path.join(_HERE, ".."))
_PROJECT = os.path.abspath(os.path.join(_RAG_IMPROVED, ".."))
sys.path.insert(0, _PROJECT)
sys.path.insert(0, _RAG_IMPROVED)

from query_rag_improved import ImprovedFAARetriever

CHUNKS_PATH = os.path.join(_RAG_IMPROVED, "processed", "final_chunks.json")
INDEX_PATH = os.path.join(_RAG_IMPROVED, "processed", "faa_index_bge.faiss")


# ── Fixtures ──────────────────────────────────────────────────────────────────
@pytest.fixture(scope="module")
def retriever():
    """Shared retriever (with reranker) for the full test session."""
    return ImprovedFAARetriever(verbose=False, load_reranker=True)


@pytest.fixture(scope="module")
def retriever_no_rerank():
    """Retriever without reranker for faster tests."""
    return ImprovedFAARetriever(verbose=False, load_reranker=False)


@pytest.fixture(scope="module")
def chunks():
    with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def faiss_index():
    return faiss.read_index(INDEX_PATH)


# ══════════════════════════════════════════════════════════════════════════════
# Group 1: Chunk integrity
# ══════════════════════════════════════════════════════════════════════════════
class TestChunkIntegrity:

    def test_chunks_not_empty(self, chunks):
        assert len(chunks) > 0, "No chunks found"

    def test_chunk_ids_unique(self, chunks):
        ids = [c["chunk_id"] for c in chunks]
        assert len(ids) == len(set(ids)), "Duplicate chunk IDs found"

    def test_chunk_id_format(self, chunks):
        pattern = re.compile(r"^(faa_v2_\d{4}|faa_\d{5})$")
        for c in chunks:
            assert pattern.match(c["chunk_id"]), \
                f"Bad chunk_id format: {c['chunk_id']}"

    def test_all_chunks_have_text(self, chunks):
        for c in chunks:
            assert c.get("text", "").strip(), \
                f"Empty text in {c['chunk_id']}"

    def test_all_chunks_have_topics(self, chunks):
        for c in chunks:
            assert c.get("topics"), f"No topics in {c['chunk_id']}"

    def test_word_count_reasonable(self, chunks):
        """All chunks should be between ~10 and ~600 words."""
        for c in chunks:
            wc = c.get("word_count", 0)
            assert 10 <= wc <= 600, \
                f"{c['chunk_id']} has {wc} words (expected 10-600)"

    def test_token_count_within_limit(self, chunks):
        """All chunks should fit within the BGE model's effective limit."""
        max_allowed = 1100
        over_limit = [c for c in chunks if c.get("token_count", 0) > max_allowed]
        assert len(over_limit) == 0, \
            f"{len(over_limit)} chunks exceed {max_allowed} tokens: " \
            f"{[c['chunk_id'] for c in over_limit[:5]]}"

    def test_no_exact_duplicate_texts(self, chunks):
        seen = set()
        for c in chunks:
            normalized = re.sub(r'\s+', ' ', c['text'].strip().lower())
            assert normalized not in seen, \
                f"Exact duplicate text in {c['chunk_id']}"
            seen.add(normalized)

    def test_metadata_fields_present(self, chunks):
        required = {"chunk_id", "source", "source_file", "page_start",
                     "page_end", "topics", "word_count", "text"}
        for c in chunks:
            missing = required - set(c.keys())
            assert not missing, \
                f"{c['chunk_id']} missing fields: {missing}"

    def test_fod_chunks_exist(self, chunks):
        """Verify that FOD-relevant chunks exist after re-chunking."""
        fod_chunks = [c for c in chunks
                      if "foreign_object_damage" in c.get("topics", [])
                      or "foreign object" in c.get("text", "").lower()]
        assert len(fod_chunks) >= 1, \
            "No FOD-related chunks found after re-chunking!"


# ══════════════════════════════════════════════════════════════════════════════
# Group 2: FAISS index
# ══════════════════════════════════════════════════════════════════════════════
class TestFAISSIndex:

    def test_index_loads(self, faiss_index):
        assert faiss_index is not None

    def test_index_type_is_flat_ip(self, faiss_index):
        assert isinstance(faiss_index, faiss.IndexFlatIP), \
            f"Expected IndexFlatIP, got {type(faiss_index)}"

    def test_index_dimension_768(self, faiss_index):
        assert faiss_index.d == 768, \
            f"Expected dim=768 (BGE), got {faiss_index.d}"

    def test_vector_count_matches_chunks(self, faiss_index, chunks):
        assert faiss_index.ntotal == len(chunks), \
            f"FAISS has {faiss_index.ntotal} vectors but {len(chunks)} chunks"

    def test_vectors_are_normalized(self, faiss_index):
        """BGE embeddings should be L2-normalized for cosine sim via IP."""
        n = faiss_index.ntotal
        d = faiss_index.d
        vecs = faiss.rev_swig_ptr(faiss_index.get_xb(), n * d)
        vecs = np.array(vecs, dtype=np.float32).reshape(n, d)
        norms = np.linalg.norm(vecs[:20], axis=1)
        assert np.allclose(norms, 1.0, atol=1e-3), \
            f"Vectors not normalized. Norms: {norms[:5]}"


# ══════════════════════════════════════════════════════════════════════════════
# Group 3: Retriever init & validation
# ══════════════════════════════════════════════════════════════════════════════
class TestRetrieverInit:

    def test_init_succeeds(self):
        r = ImprovedFAARetriever(verbose=False, load_reranker=False)
        assert r is not None

    def test_missing_index_raises(self):
        with pytest.raises(FileNotFoundError):
            ImprovedFAARetriever(
                index_path="/nonexistent.faiss", verbose=False
            )

    def test_missing_chunks_raises(self):
        with pytest.raises(FileNotFoundError):
            ImprovedFAARetriever(
                chunks_path="/nonexistent.json", verbose=False
            )

    def test_empty_query_raises(self, retriever_no_rerank):
        with pytest.raises(ValueError, match="non-empty"):
            retriever_no_rerank.search("")

    def test_whitespace_query_raises(self, retriever_no_rerank):
        with pytest.raises(ValueError, match="non-empty"):
            retriever_no_rerank.search("   ")

    def test_invalid_top_k(self, retriever_no_rerank):
        with pytest.raises(ValueError, match="top_k"):
            retriever_no_rerank.search("test", top_k=0)

    def test_invalid_mode(self, retriever_no_rerank):
        with pytest.raises(ValueError):
            retriever_no_rerank.search("test", mode="invalid")


# ══════════════════════════════════════════════════════════════════════════════
# Group 4: Result structure (all modes)
# ══════════════════════════════════════════════════════════════════════════════
class TestResultStructure:

    REQUIRED_KEYS = {
        "chunk_id", "source", "source_file", "pages",
        "section", "topics", "word_count", "text",
        "similarity_score",
    }

    @pytest.mark.parametrize("mode", ["faiss", "bm25", "hybrid"])
    def test_result_keys_present(self, retriever_no_rerank, mode):
        results = retriever_no_rerank.search(
            "turbine inspection", top_k=3, mode=mode
        )
        for r in results:
            missing = self.REQUIRED_KEYS - set(r.keys())
            assert not missing, f"Missing keys in {mode}: {missing}"

    @pytest.mark.parametrize("mode", ["faiss", "bm25", "hybrid"])
    def test_result_count(self, retriever_no_rerank, mode):
        results = retriever_no_rerank.search(
            "compressor blade damage", top_k=5, mode=mode
        )
        assert len(results) == 5, \
            f"Expected 5 results in {mode}, got {len(results)}"

    def test_faiss_returns_cosine_scores(self, retriever_no_rerank):
        results = retriever_no_rerank.search(
            "oil system", top_k=3, mode="faiss"
        )
        for r in results:
            assert "cosine_similarity" in r

    def test_bm25_returns_bm25_scores(self, retriever_no_rerank):
        results = retriever_no_rerank.search(
            "oil system", top_k=3, mode="bm25"
        )
        for r in results:
            assert "bm25_score" in r

    def test_hybrid_returns_rrf_scores(self, retriever_no_rerank):
        results = retriever_no_rerank.search(
            "oil system", top_k=3, mode="hybrid"
        )
        for r in results:
            assert "rrf_score" in r

    def test_reranked_returns_rerank_scores(self, retriever):
        results = retriever.search(
            "oil system", top_k=3, mode="hybrid+rerank"
        )
        for r in results:
            assert "rerank_score" in r

    def test_diagnostic_mode(self, retriever):
        results = retriever.search(
            "turbine blade", top_k=3, mode="hybrid+rerank",
            diagnostic=True,
        )
        for r in results:
            assert "_diagnostic" in r
            diag = r["_diagnostic"]
            assert "faiss_rank" in diag
            assert "rerank_score" in diag
            assert "final_rank" in diag

    def test_text_is_nonempty(self, retriever_no_rerank):
        results = retriever_no_rerank.search(
            "compressor cleaning", top_k=3, mode="hybrid"
        )
        for r in results:
            assert r["text"].strip(), "Empty text in result"


# ══════════════════════════════════════════════════════════════════════════════
# Group 5: Relevance spot-checks
# ══════════════════════════════════════════════════════════════════════════════
class TestRelevanceSpotCheck:

    @pytest.mark.parametrize("query,expected_topic", [
        ("magnetic chip detector function", "magnetic_chip_detector"),
        ("compressor blade damage inspection", "compressor_blades"),
        ("FADEC digital engine control system", "fadec"),
        ("exhaust gas temperature EGT monitoring", "egt"),
        ("turbine blade creep high temperature", "turbine_blades"),
        ("lubrication oil system bearing", "lubrication"),
    ])
    def test_topic_in_top5_hybrid(self, retriever_no_rerank, query, expected_topic):
        results = retriever_no_rerank.search(query, top_k=5, mode="hybrid")
        retrieved_topics = {t for r in results for t in r.get("topics", [])}
        assert expected_topic in retrieved_topics, (
            f"Expected topic {expected_topic!r} not in top-5 for: {query!r}\n"
            f"Retrieved topics: {retrieved_topics}"
        )

    def test_fod_question_finds_fod_content(self, retriever_no_rerank):
        """
        The critical test: "What is foreign object damage?" should
        retrieve chunks about FOD, not just combustion inspection.
        """
        results = retriever_no_rerank.search(
            "What is foreign object damage in a turbine engine?",
            top_k=5, mode="hybrid",
        )
        fod_found = False
        for r in results:
            text_lower = r["text"].lower()
            if ("foreign object" in text_lower
                    or "fod" in text_lower
                    or "foreign_object_damage" in r.get("topics", [])):
                fod_found = True
                break
        assert fod_found, (
            "FOD question did not retrieve any FOD-related content in top 5!\n"
            f"Retrieved chunk_ids: {[r['chunk_id'] for r in results]}\n"
            f"Retrieved topics: {[r['topics'] for r in results]}"
        )

    def test_fod_question_reranked(self, retriever):
        """FOD question with full reranking should put FOD content at top."""
        results = retriever.search(
            "What is foreign object damage in a turbine engine?",
            top_k=5, mode="hybrid+rerank",
        )
        # Check at least one FOD chunk in top 3
        fod_in_top3 = False
        for r in results[:3]:
            text_lower = r["text"].lower()
            if "foreign object" in text_lower or "fod" in text_lower:
                fod_in_top3 = True
                break
        assert fod_in_top3, (
            "FOD question: reranked top-3 has no FOD content!\n"
            f"Top 3 chunk_ids: {[r['chunk_id'] for r in results[:3]]}"
        )

    def test_bm25_catches_keyword_queries(self, retriever_no_rerank):
        """BM25 should excel at exact-match keyword queries."""
        results = retriever_no_rerank.search(
            "FADEC", top_k=5, mode="bm25"
        )
        fadec_found = any(
            "fadec" in r["text"].lower() for r in results
        )
        assert fadec_found, "BM25 should find FADEC-mentioning chunks"


# ══════════════════════════════════════════════════════════════════════════════
# Group 6: Phase 8 Regression Tests (metadata, alignment, citations, ranking)
# ══════════════════════════════════════════════════════════════════════════════
class TestPhase3Regressions:

    def test_q26_combustion_section_metadata_fixed(self, chunks):
        """faa_00176 & faa_00177 must be Combustion Section, not Engine Shutdown."""
        by_id = {c["chunk_id"]: c for c in chunks}
        for cid in ("faa_00176", "faa_00177"):
            assert by_id[cid]["section"] == "Combustion Section", (
                f"{cid} has wrong section: {by_id[cid]['section']!r}"
            )

    def test_compressor_stall_section_metadata_fixed(self, chunks):
        """faa_00353 & faa_00354 must be Turbine Engine Fuel System, not Water Injection."""
        by_id = {c["chunk_id"]: c for c in chunks}
        for cid in ("faa_00353", "faa_00354"):
            assert "Turbine Engine Fuel System" in by_id[cid]["section"], (
                f"{cid} has wrong section: {by_id[cid]['section']!r}"
            )

    def test_merged_word_artifacts_repaired(self, chunks):
        """Known PDF extraction merged-word artifacts must be fixed."""
        by_id = {c["chunk_id"]: c for c in chunks}
        assert "A full authority" in by_id["faa_00367"]["text"]
        assert "Thermal efficiency is a prime factor" in by_id["faa_00220"]["text"]
        assert "displaced to the rear" in by_id["faa_00002"]["text"]

    def test_faiss_bm25_chunk_alignment(self, faiss_index, chunks):
        """Persisted bm25_index.pkl must match FAISS vector count and exact chunk ID order."""
        import pickle
        bm25_path = os.path.join(_RAG_IMPROVED, "processed", "bm25_index.pkl")
        assert os.path.exists(bm25_path), "Persisted bm25_index.pkl missing"
        with open(bm25_path, "rb") as f:
            payload = pickle.load(f)
        assert payload["bm25"].corpus_size == len(chunks) == faiss_index.ntotal
        assert payload["chunk_ids"] == [c["chunk_id"] for c in chunks]

    def test_page_citations_include_handbook_pages(self, retriever):
        """Retrieved results must include both PDF and FAA printed handbook page citations."""
        results = retriever.search("What is foreign object damage in a turbine engine?", top_k=3)
        for r in results:
            assert r.get("pdf_page_start") is not None
            assert r.get("printed_page_start"), f"Missing printed_page_start in {r['chunk_id']}"
            assert "Handbook" in r["pages"], f"pages citation missing Handbook page: {r['pages']}"

    def test_regression_compressor_stall(self, retriever):
        results = retriever.search("What causes compressor stall in a turbine engine?", top_k=5)
        assert any("stall" in r["text"].lower() and "compressor" in r["text"].lower() for r in results[:3])

    def test_regression_turbine_blade_overheating(self, retriever):
        results = retriever.search("How are turbine blades affected by extreme temperatures?", top_k=5)
        assert any("turbine" in r["text"].lower() and ("heat" in r["text"].lower() or "temperature" in r["text"].lower()) for r in results[:3])

    def test_regression_engine_vibration(self, retriever):
        results = retriever.search("How is engine vibration detected and diagnosed?", top_k=5)
        assert any("vibration" in r["text"].lower() or "resonance" in r["text"].lower() for r in results[:3])

    def test_regression_turbine_anti_icing(self, retriever):
        results = retriever.search("How is anti-icing accomplished in a turbine engine?", top_k=5)
        assert "Propellers" not in (results[0].get("chapter") or ""), (
            f"Rank 1 for turbine anti-icing should not be Propellers: {results[0]['chunk_id']}"
        )
        assert any(
            ("anti-ic" in r["text"].lower() or "ice" in r["text"].lower())
            and "Propellers" not in (r.get("chapter") or "")
            for r in results[:5]
        )

    def test_regression_oil_filter_bypass(self, retriever):
        results = retriever.search("What happens when a turbine engine oil filter bypasses?", top_k=5)
        assert any("bypass" in r["text"].lower() and "oil" in r["text"].lower() for r in results[:3])

    def test_regression_fuel_metering(self, retriever):
        results = retriever.search("How does the fuel metering unit schedule fuel flow?", top_k=5)
        assert any(
            ("fuel" in r["text"].lower() and ("schedule" in r["text"].lower() or "meter" in r["text"].lower() or "fadec" in r["text"].lower()))
            for r in results[:3]
        )


# ══════════════════════════════════════════════════════════════════════════════
# Group 7: Frozen LLM-Ready Retrieval Interface Tests
# ══════════════════════════════════════════════════════════════════════════════
class TestLLMRetrievalInterface:

    def test_frozen_config_exists(self):
        cfg_path = os.path.join(_RAG_IMPROVED, "processed", "retrieval_config_frozen.json")
        assert os.path.exists(cfg_path), "retrieval_config_frozen.json not found"
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        assert cfg.get("mode") in ("faiss", "bm25", "hybrid", "hybrid+rerank")
        assert cfg.get("candidates") >= 10

    def test_interface_returns_structured_evidence(self):
        from retriever_interface import AeroEngineRAGInterface
        iface = AeroEngineRAGInterface(verbose=False)
        resp = iface.retrieve("What is foreign object damage in a turbine engine?", top_k=3)
        assert resp.question == "What is foreign object damage in a turbine engine?"
        assert len(resp.evidence) == 3
        ev0 = resp.evidence[0]
        assert ev0.rank == 1
        assert ev0.chunk_id.startswith("faa_")
        assert ev0.text.strip()
        assert ev0.chapter and ev0.section
        assert "Handbook" in ev0.page_citation
        assert "final_score" in ev0.scores
        payload = resp.to_dict()
        assert len(payload["evidence"]) == 3
        ctx = resp.format_context_for_llm()
        assert ev0.chunk_id in ctx and ev0.page_citation in ctx



