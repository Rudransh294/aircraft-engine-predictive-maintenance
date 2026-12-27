"""
query_rag_improved.py — Hybrid RAG Retriever (FAISS + BM25 + RRF + Reranker)
=============================================================================
Improvements over the original query_rag.py:
  1. BAAI/bge-base-en-v1.5 embeddings (768-dim) with cosine similarity.
  2. BM25 keyword retrieval for lexical matching (catches FOD, FADEC, etc.).
  3. Reciprocal Rank Fusion to merge FAISS + BM25 candidate rankings.
  4. Cross-encoder reranking (ms-marco-MiniLM-L-6-v2) for final scoring.
  5. Diagnostic mode shows per-stage ranks and scores.
  6. Backward-compatible API: search() returns the same dict structure.
  7. Multiple retrieval modes: 'faiss', 'bm25', 'hybrid', 'hybrid+rerank'.

Dependencies: sentence-transformers, faiss-cpu, rank-bm25, numpy
"""

import json
import os
import pickle
import re
import sys
import math
import numpy as np
import faiss
from typing import List, Dict, Optional, Literal
from sentence_transformers import SentenceTransformer, CrossEncoder
from rank_bm25 import BM25Okapi

# ── Default paths ─────────────────────────────────────────────────────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
INDEX_PATH = os.path.join(_HERE, "processed", "faa_index_bge.faiss")
CHUNKS_PATH = os.path.join(_HERE, "processed", "final_chunks.json")
BM25_PATH = os.path.join(_HERE, "processed", "bm25_index.pkl")

EMBED_MODEL = "BAAI/bge-base-en-v1.5"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# BGE models recommend a query instruction prefix for asymmetric retrieval
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def format_chunk_for_indexing(chunk: Dict) -> str:
    """
    Format chunk with concise verified FAA chapter/section context for
    dense embedding, BM25 indexing, and cross-encoder reranking.
    Keeps header compact (~8-12 tokens) so body text is not truncated.
    """
    chapter = (chunk.get("chapter") or "").strip()
    section = (chunk.get("section") or "").strip()
    text = (chunk.get("text") or "").strip()
    parts = [p for p in (chapter, section) if p]
    if parts:
        return f"{' — '.join(parts)}\n{text}"
    return text


def _tokenize_for_bm25(text: str) -> List[str]:
    """
    Aviation-aware tokenizer for BM25.

    Preserves critical technical acronyms and multi-word terms before
    lowercasing. This prevents 'N1', 'EGT', 'FOD', 'FADEC' etc. from
    being split or lost due to punctuation removal.
    """
    # Step 1: protect known acronyms and multi-word aviation terms
    AVIATION_TERMS = [
        # Acronyms that must stay uppercase for BM25 matching
        "FADEC", "EGT", "TIT", "ITT", "TGT", "JPT",   # temperatures / controls
        "N1", "N2", "N3",                                # spool speeds
        "FOD",                                           # foreign object damage
        "SOAP", "MCD",                                   # oil analysis / chip detector
        "APU", "HPT", "LPT", "HPC", "LPC",              # engine sections
        "VIGV", "VSV", "VBV",                            # variable geometry
        "EEC", "ECU", "ECN",                             # electronic controls
        "HMU", "FCU", "FMU",                             # fuel management
        "CDP", "CIP", "CIT",                             # compressor pressure/temp
        "TLA", "PLA",                                    # thrust lever
    ]

    # Protect bigrams / multi-word terms by joining with underscore
    BIGRAMS = [
        "compressor stall", "compressor surge", "compressor wash",
        "chip detector", "nozzle guide vane", "foreign object damage",
        "foreign object",
        "hot section", "cold section", "fan blade",
        "turbine blade", "compressor blade", "rotor blade",
        "oil pressure", "oil temperature", "oil consumption",
        "fuel nozzle", "fuel pump", "fuel control",
        "bearing failure", "bearing damage",
        "exhaust gas temperature",
        "turbine inlet temperature",
        "low pressure", "high pressure",
        "anti-icing", "de-icing",
    ]

    # Protect bigrams first (before any splitting)
    for bigram in BIGRAMS:
        protected = bigram.replace(" ", "_").replace("-", "_")
        # Case-insensitive replacement
        text = re.sub(re.escape(bigram), protected, text, flags=re.IGNORECASE)

    # Lowercase everything
    text = text.lower()

    # Remove punctuation but keep underscores (bigram placeholders) and hyphens in acronyms
    text = re.sub(r'[^\w\s]', ' ', text)

    tokens = []
    for word in text.split():
        if len(word) <= 1:
            continue
        # Expand underscore-joined bigrams back to individual tokens + keep the joined form
        if '_' in word:
            parts = word.split('_')
            tokens.append(word)          # keep joined form for phrase matching
            tokens.extend(p for p in parts if len(p) > 1)
        else:
            tokens.append(word)

    # Also add original-case acronyms (lowercase) so queries work both ways
    for acr in AVIATION_TERMS:
        if acr.lower() in ' '.join(tokens):
            tokens.append(acr.lower())

    return tokens


class ImprovedFAARetriever:
    """
    Hybrid RAG retriever for FAA Powerplant Handbook.

    Retrieval pipeline:
      1. FAISS (dense): cosine similarity via IndexFlatIP on BGE embeddings.
      2. BM25 (sparse): keyword-based ranking using BM25Okapi.
      3. RRF: Reciprocal Rank Fusion merges both rankings.
      4. Reranker: Cross-encoder scores top candidates for final ranking.

    Modes:
      'faiss'          — dense retrieval only
      'bm25'           — sparse retrieval only
      'hybrid'         — FAISS + BM25 with RRF
      'hybrid+rerank'  — hybrid + cross-encoder reranking (best quality)
    """

    # ── Domain keyword maps ──────────────────────────────────────────────
    # Maps subsystem labels to keywords that trigger soft boosting.
    # Topics must match metadata 'topics' list in chunks.
    DOMAIN_KEYWORDS: Dict[str, List[str]] = {
        "gas_turbine":    ["gas turbine", "jet engine", "turbine engine", "turbofan",
                           "turbojet", "turboprop", "turboshaft"],
        "compressor":     ["compressor", "compressor stall", "compressor surge",
                           "compressor blade", "compressor cleaning", "fouling", "contamination"],
        "combustion":     ["combustion", "combustor", "combustion chamber", "flame",
                           "fuel nozzle", "atomize", "rich", "lean"],
        "turbine":        ["turbine blade", "turbine inlet", "nozzle guide vane", "ngv",
                           "hot section", "creep", "thermal fatigue"],
        "fuel_system":    ["fadec", "fuel control", "fmu", "hmu", "fcu", "fuel nozzle",
                           "fuel flow", "metering", "throttle"],
        "lubrication":    ["lubrication", "oil system", "oil pump", "scavenge",
                           "oil filter", "oil pressure", "oil temperature"],
        "bearings":       ["bearing", "rolling element", "ball bearing", "roller bearing",
                           "journal bearing", "thrust bearing"],
        "inspection":     ["inspection", "borescope", "ndt", "eddy current",
                           "pre-flight", "post-flight", "walk-around"],
        "troubleshooting":["troubleshoot", "fault", "malfunction", "defect",
                           "overtemperature", "over-temperature", "unstart"],
        "condition_monitoring": ["egt", "n1", "n2", "vibration", "oil analysis",
                                 "chip detector", "soap", "wear metal"],
    }

    def __init__(
        self,
        index_path: str = INDEX_PATH,
        chunks_path: str = CHUNKS_PATH,
        embed_model: str = EMBED_MODEL,
        rerank_model: str = RERANK_MODEL,
        load_reranker: bool = True,
        verbose: bool = True,
    ):
        # ── Validate paths ────────────────────────────────────────────────
        if not os.path.exists(index_path):
            raise FileNotFoundError(
                f"FAISS index not found at: {index_path}\n"
                "Run generate_embeddings_improved.py first."
            )
        if not os.path.exists(chunks_path):
            raise FileNotFoundError(
                f"Chunks not found at: {chunks_path}\n"
                "Run integrate_jsonl_chunks.py first."
            )

        # ── Load FAISS index ──────────────────────────────────────────────
        if verbose:
            print(f"[ImprovedRetriever] Loading FAISS index: {index_path}")
        self.index = faiss.read_index(index_path)

        # ── Load chunks ───────────────────────────────────────────────────
        if verbose:
            print(f"[ImprovedRetriever] Loading chunks: {chunks_path}")
        with open(chunks_path, "r", encoding="utf-8") as f:
            if chunks_path.endswith(".jsonl"):
                self.chunks = [json.loads(line) for line in f if line.strip()]
            else:
                self.chunks = json.load(f)

        if self.index.ntotal != len(self.chunks):
            raise RuntimeError(
                f"FAISS vectors ({self.index.ntotal}) != chunks ({len(self.chunks)}). "
                "Rebuild with generate_embeddings_improved.py."
            )

        # ── Load embedding model ──────────────────────────────────────────
        if verbose:
            print(f"[ImprovedRetriever] Loading embedding model: {embed_model}")
        self.embed_model = SentenceTransformer(embed_model)
        self.embed_model_name = embed_model

        # ── Load or build BM25 index ──────────────────────────────────────
        use_saved_bm25 = (
            os.path.abspath(chunks_path) == os.path.abspath(CHUNKS_PATH)
            and os.path.exists(BM25_PATH)
        )
        self.bm25 = None
        if use_saved_bm25:
            try:
                with open(BM25_PATH, "rb") as f:
                    bm25_payload = pickle.load(f)
                saved_bm25 = bm25_payload.get("bm25") if isinstance(bm25_payload, dict) else bm25_payload
                saved_ids = bm25_payload.get("chunk_ids") if isinstance(bm25_payload, dict) else None
                current_ids = [c.get("chunk_id") for c in self.chunks]
                if (
                    saved_bm25 is not None
                    and getattr(saved_bm25, "corpus_size", None) == len(self.chunks)
                    and (saved_ids is None or saved_ids == current_ids)
                ):
                    self.bm25 = saved_bm25
                    if verbose:
                        print(f"[ImprovedRetriever] Loaded aligned BM25 index: {BM25_PATH}")
            except Exception:
                self.bm25 = None

        if self.bm25 is None:
            if verbose:
                print("[ImprovedRetriever] Building BM25 index...")
            corpus_tokenized = [_tokenize_for_bm25(format_chunk_for_indexing(c)) for c in self.chunks]
            self.bm25 = BM25Okapi(corpus_tokenized)

        # ── Load cross-encoder reranker ───────────────────────────────────
        self.reranker = None
        if load_reranker:
            if verbose:
                print(f"[ImprovedRetriever] Loading reranker: {rerank_model}")
            self.reranker = CrossEncoder(rerank_model)
            self.rerank_model_name = rerank_model

        if verbose:
            print(
                f"[ImprovedRetriever] Ready — {len(self.chunks)} chunks, "
                f"dim={self.index.d}, BM25 built, "
                f"reranker={'loaded' if self.reranker else 'disabled'}\n"
            )

    # ── Domain detection ──────────────────────────────────────────────────
    def _detect_domain(self, query: str) -> List[str]:
        """
        Identify the aviation subsystem(s) most relevant to the query.
        Returns a list of domain labels (may be empty if no match).
        """
        q_lower = query.lower()
        matched = []
        for domain, keywords in self.DOMAIN_KEYWORDS.items():
            if any(kw in q_lower for kw in keywords):
                matched.append(domain)
        return matched

    def _apply_domain_boost(
        self,
        candidates: List[Dict],
        domains: List[str],
        boost: float = 0.15,
    ) -> List[Dict]:
        """
        Soft-boost RRF scores for candidates whose chunk topics overlap
        with the detected query domains.  Boost is additive and capped at
        +`boost` fraction of the original score so the ranking shift is
        gentle — it never overrides a clearly better result.

        Parameters
        ----------
        candidates : list of result dicts (must have 'rrf_score' or 'faiss_score')
        domains    : detected domain labels for this query
        boost      : fractional score multiplier (default 0.15 = 15% boost)
        """
        if not domains or not candidates:
            return candidates

        domain_topics: set = set()
        for d in domains:
            domain_topics.update(self.DOMAIN_KEYWORDS.get(d, []))

        for c in candidates:
            chunk = c.get("chunk", {})
            chunk_topics = set(t.lower() for t in (chunk.get("topics") or []) if t)
            chapter = chunk.get("chapter")
            if chapter:
                chunk_topics.add(str(chapter).lower())
            section = chunk.get("section")
            if section:
                chunk_topics.add(str(section).lower())

            overlap = chunk_topics & domain_topics
            if overlap:
                score_field = "rrf_score" if "rrf_score" in c else "faiss_score"
                base = c.get(score_field, 0.0)
                c[score_field] = base * (1.0 + boost)
                c["_domain_boost"] = True
                c["_domain_matched"] = list(overlap)[:3]

        # Re-sort after boosting
        score_field = "rrf_score" if "rrf_score" in candidates[0] else "faiss_score"
        candidates.sort(key=lambda x: x.get(score_field, 0.0), reverse=True)
        for i, c in enumerate(candidates, 1):
            c["fusion_rank"] = i

        return candidates

    # ── Dense retrieval (FAISS) ───────────────────────────────────────────
    def _search_faiss(self, query: str, top_k: int = 20) -> List[Dict]:
        """Retrieve top-k by cosine similarity (IndexFlatIP on normalized vecs)."""
        query_vec = self.embed_model.encode(
            [BGE_QUERY_PREFIX + query.strip()],
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(np.float32)

        scores, indices = self.index.search(query_vec, top_k)

        results = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0])):
            if idx < 0 or idx >= len(self.chunks):
                continue
            chunk = self.chunks[idx]
            results.append({
                "chunk_idx": int(idx),
                "chunk_id": chunk.get("chunk_id"),
                "faiss_score": float(score),      # cosine similarity
                "faiss_rank": rank + 1,
                "chunk": chunk,
            })
        return results

    # ── Sparse retrieval (BM25) ───────────────────────────────────────────
    def _search_bm25(self, query: str, top_k: int = 20) -> List[Dict]:
        """Retrieve top-k by BM25 keyword score."""
        query_tokens = _tokenize_for_bm25(query)
        bm25_scores = self.bm25.get_scores(query_tokens)

        # Get top-k indices
        top_indices = np.argsort(bm25_scores)[::-1][:top_k]

        results = []
        for rank, idx in enumerate(top_indices):
            if bm25_scores[idx] <= 0:
                continue
            chunk = self.chunks[idx]
            results.append({
                "chunk_idx": int(idx),
                "chunk_id": chunk.get("chunk_id"),
                "bm25_score": float(bm25_scores[idx]),
                "bm25_rank": rank + 1,
                "chunk": chunk,
            })
        return results

    # ── Reciprocal Rank Fusion ────────────────────────────────────────────
    @staticmethod
    def _reciprocal_rank_fusion(
        rankings: List[List[Dict]],
        rank_key: str = "rank",
        k: int = 60,
        weights: Optional[List[float]] = None,
    ) -> List[Dict]:
        """
        Merge multiple rankings using weighted Reciprocal Rank Fusion (RRF).

        RRF score = Σ w_i / (k + rank_i) for each ranking list i.
        k=60 is the standard constant from the original paper.
        """
        if weights is None:
            weights = [1.0 / len(rankings)] * len(rankings) if rankings else []

        fused_scores: Dict[int, float] = {}
        chunk_data: Dict[int, Dict] = {}

        for ranking, weight in zip(rankings, weights):
            for item in ranking:
                idx = item["chunk_idx"]
                rank = item.get("faiss_rank") or item.get("bm25_rank") or 999
                fused_scores[idx] = fused_scores.get(idx, 0.0) + float(weight) / (k + rank)

                if idx not in chunk_data:
                    chunk_data[idx] = item.copy()
                else:
                    # Merge scores from different sources
                    chunk_data[idx].update({
                        key: val for key, val in item.items()
                        if key not in chunk_data[idx]
                    })

        # Sort by RRF score descending
        sorted_indices = sorted(fused_scores.keys(),
                                 key=lambda x: fused_scores[x], reverse=True)

        results = []
        for fusion_rank, idx in enumerate(sorted_indices, 1):
            entry = chunk_data[idx]
            entry["rrf_score"] = fused_scores[idx]
            entry["fusion_rank"] = fusion_rank
            results.append(entry)

        return results

    # ── Engine-architecture scope alignment ───────────────────────────────
    @staticmethod
    def _is_engine_scope_mismatch(query: str, chunk: Dict) -> bool:
        """
        Detect clear engine-architecture scope mismatch using verified FAA
        chapter/section metadata and exclusive reciprocating/propeller text cues
        (e.g. a 'turbine engine' query matching Chapter 7 'Propellers',
        'Reciprocating Engine' sections, or carburetor-only passages).
        """
        q = query.lower()
        ch = (chunk.get("chapter") or "").lower()
        sec = (chunk.get("section") or "").lower()
        txt = (chunk.get("text") or "").lower()

        q_turbine = any(k in q for k in ("turbine", "turbofan", "turbojet", "turboshaft", "jet engine"))
        q_recip = any(k in q for k in ("reciprocating", "piston", "cylinder", "carburetor", "magneto"))
        q_prop = "propeller" in q or "prop " in q

        if q_turbine and not q_prop and "propeller" in ch:
            return True
        if q_turbine and not q_recip:
            if "reciprocating" in sec:
                return True
            has_turbine_mention = any(k in txt for k in ("turbine", "turbofan", "turbojet", "turboprop", "turboshaft", "jet engine"))
            has_recip_only = any(k in txt for k in ("carburetor", "reciprocating engine", "piston engine"))
            if has_recip_only and not has_turbine_mention:
                return True
        if q_recip and not q_turbine and "turbine" in sec and "reciprocating" not in sec:
            return True
        return False

    # ── Cross-encoder reranking ───────────────────────────────────────────
    def _rerank(
        self,
        query: str,
        candidates: List[Dict],
        top_k: int = 5,
        rrf_anchor_weight: float = 0.0,
    ) -> List[Dict]:
        """
        Score candidates with cross-encoder (including chapter/section context)
        and return top-k. Optionally anchors with normalized RRF rank
        (`rrf_anchor_weight` in [0, 1]) to prevent noisy cross-encoder logits
        from overturning strong FAISS+BM25 consensus hits.
        """
        if not self.reranker or not candidates:
            return candidates[:top_k]

        pairs = [(query, format_chunk_for_indexing(c["chunk"])) for c in candidates]
        scores = self.reranker.predict(pairs)

        for i, c in enumerate(candidates):
            score = float(scores[i])
            if self._is_engine_scope_mismatch(query, c["chunk"]):
                score -= 2.5
                c["_scope_penalty"] = True
            c["rerank_score"] = score

        if rrf_anchor_weight > 0.0:
            # Rank-based blend: combine cross-encoder rank and RRF fusion rank
            ce_order = sorted(range(len(candidates)), key=lambda i: candidates[i]["rerank_score"], reverse=True)
            ce_rank = {idx: r + 1 for r, idx in enumerate(ce_order)}
            for i, c in enumerate(candidates):
                r_ce = ce_rank[i]
                r_rrf = c.get("fusion_rank", len(candidates))
                c["blended_score"] = (
                    (1.0 - rrf_anchor_weight) / (10.0 + r_ce)
                    + rrf_anchor_weight / (10.0 + r_rrf)
                )
            reranked = sorted(candidates, key=lambda x: x["blended_score"], reverse=True)
        else:
            reranked = sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)

        for rank, c in enumerate(reranked, 1):
            c["final_rank"] = rank

        return reranked[:top_k]

    # ── Public API ────────────────────────────────────────────────────────
    def search(
        self,
        query: str,
        top_k: int = 5,
        mode: Literal["faiss", "bm25", "hybrid", "hybrid+rerank",
                      "hybrid+rerank+domain"] = "hybrid+rerank",
        candidates: int = 20,
        diagnostic: bool = False,
        domain_boost: float = 0.0,
        faiss_weight: float = 0.5,
        bm25_weight: float = 0.5,
        rrf_k: int = 60,
        rrf_anchor_weight: float = 0.0,
        faiss_k: Optional[int] = None,
        bm25_k: Optional[int] = None,
    ) -> List[Dict]:
        """
        Retrieve the top-k most relevant chunks for a query.

        Parameters
        ----------
        query        : Natural-language question or keyword string.
        top_k        : Number of results to return (1–50).
        mode         : Retrieval strategy.
                       'faiss'                  — dense retrieval only
                       'bm25'                   — sparse retrieval only
                       'hybrid'                 — FAISS + BM25 with RRF
                       'hybrid+rerank'          — hybrid + cross-encoder (best quality)
                       'hybrid+rerank+domain'   — hybrid+rerank with domain soft-boost
        candidates   : Number of candidates from each source.
        diagnostic   : Include per-stage ranking info in results.
        domain_boost : Fractional boost for domain-matching chunks
                       (0.0 = off, 0.15 = default when mode includes +domain).

        Returns
        -------
        List of result dicts sorted by relevance (most relevant first).
        """
        if not query or not query.strip():
            raise ValueError("query must be a non-empty string.")
        if not isinstance(top_k, int) or top_k < 1 or top_k > 50:
            raise ValueError("top_k must be an integer between 1 and 50.")

        query = query.strip()

        # Domain detection
        detected_domains = self._detect_domain(query)

        # ── Retrieve candidates ───────────────────────────────────────────
        if mode == "faiss":
            raw_results = self._search_faiss(query, candidates)
            for r in raw_results:
                r["final_rank"] = r["faiss_rank"]

        elif mode == "bm25":
            raw_results = self._search_bm25(query, candidates)
            for r in raw_results:
                r["final_rank"] = r["bm25_rank"]

        elif mode in ("hybrid", "hybrid+rerank", "hybrid+rerank+domain"):
            fk = int(faiss_k) if faiss_k is not None else candidates
            bk = int(bm25_k) if bm25_k is not None else candidates
            faiss_results = self._search_faiss(query, fk)
            bm25_results = self._search_bm25(query, bk)
            fused = self._reciprocal_rank_fusion(
                [faiss_results, bm25_results],
                k=rrf_k,
                weights=[faiss_weight, bm25_weight],
            )

            # Apply symmetrical engine-architecture scope down-weighting in RRF
            scope_adjusted = False
            for item in fused:
                if self._is_engine_scope_mismatch(query, item["chunk"]):
                    item["rrf_score"] *= 0.4
                    item["_scope_penalty"] = True
                    scope_adjusted = True
            if scope_adjusted:
                fused.sort(key=lambda x: x["rrf_score"], reverse=True)
                for i, item in enumerate(fused, 1):
                    item["fusion_rank"] = i

            # Soft domain boosting before reranking
            if mode == "hybrid+rerank+domain" and detected_domains:
                boost_amount = domain_boost if domain_boost > 0 else 0.15
                fused = self._apply_domain_boost(fused, detected_domains, boost_amount)

            if mode in ("hybrid+rerank", "hybrid+rerank+domain") and self.reranker:
                rerank_pool = fused[:min(len(fused), candidates)]
                raw_results = self._rerank(query, rerank_pool, top_k, rrf_anchor_weight=rrf_anchor_weight)
            else:
                raw_results = fused[:top_k]
                for r in raw_results:
                    r["final_rank"] = r["fusion_rank"]
        else:
            raise ValueError(f"Unknown mode: {mode!r}")

        # ── Build output ──────────────────────────────────────────────────
        results = []
        for r in raw_results[:top_k]:
            chunk = r["chunk"]
            page_s = chunk.get("page_start")
            page_e = chunk.get("page_end")
            pr_s = chunk.get("printed_page_start")
            pr_e = chunk.get("printed_page_end")
            if chunk.get("pages"):
                pages = chunk["pages"]
            elif page_s is not None and page_e is not None:
                pdf_range = f"{page_s}" if page_s == page_e else f"{page_s}–{page_e}"
                if pr_s:
                    pr_range = f"{pr_s}" if (not pr_e or pr_s == pr_e) else f"{pr_s}–{pr_e}"
                    doc_label = "Thesis" if chunk.get("source_file") == "book.pdf" else "Handbook"
                    pages = f"PDF {pdf_range} ({doc_label} {pr_range})"
                else:
                    pages = f"{page_s}–{page_e}"
            else:
                pages = "unknown"

            result = {
                "chunk_id": chunk.get("chunk_id"),
                "source": chunk.get("source", "FAA Powerplant Handbook"),
                "source_file": chunk.get("source_file"),
                "chapter": chunk.get("chapter"),
                "chapter_number": chunk.get("chapter_number"),
                "subsection": chunk.get("subsection"),
                "pages": pages,
                "page_start": page_s,
                "page_end": page_e,
                "pdf_page_start": chunk.get("pdf_page_start", page_s),
                "pdf_page_end": chunk.get("pdf_page_end", page_e),
                "printed_page_start": pr_s,
                "printed_page_end": pr_e,
                "section": chunk.get("section"),
                "topics": chunk.get("topics", []),
                "word_count": chunk.get("word_count"),
                "text": chunk.get("text", ""),
                "final_rank": r.get("final_rank"),
                "faiss_rank": r.get("faiss_rank"),
                "bm25_rank": r.get("bm25_rank"),
                "rrf_rank": r.get("fusion_rank"),
            }

            # Add scores depending on mode
            if "faiss_score" in r:
                result["cosine_similarity"] = r["faiss_score"]
            if "bm25_score" in r:
                result["bm25_score"] = r["bm25_score"]
            if "rrf_score" in r:
                result["rrf_score"] = r["rrf_score"]
            if "rerank_score" in r:
                result["rerank_score"] = r["rerank_score"]

            # Backward compatibility
            result["similarity_score"] = r.get("rerank_score",
                                                r.get("rrf_score",
                                                      r.get("faiss_score", 0.0)))

            if diagnostic:
                result["_diagnostic"] = {
                    "faiss_rank": r.get("faiss_rank"),
                    "faiss_score": r.get("faiss_score"),
                    "bm25_rank": r.get("bm25_rank"),
                    "bm25_score": r.get("bm25_score"),
                    "fusion_rank": r.get("fusion_rank"),
                    "rrf_score": r.get("rrf_score"),
                    "rerank_score": r.get("rerank_score"),
                    "final_rank": r.get("final_rank"),
                    "domain_boost_applied": r.get("_domain_boost", False),
                    "domain_matched_topics": r.get("_domain_matched", []),
                    "detected_domains": detected_domains,
                }

            results.append(result)

        return results

    def search_with_display(
        self,
        query: str,
        top_k: int = 5,
        mode: str = "hybrid+rerank",
        diagnostic: bool = True,
    ) -> List[Dict]:
        """search() + pretty-print results to stdout."""
        print(f"\n{'─'*70}")
        print(f"QUERY: {query!r}")
        print(f"MODE:  {mode}")
        print(f"{'─'*70}")

        results = self.search(query, top_k, mode=mode, diagnostic=diagnostic)

        if not results:
            print("  No results returned.")
            return results

        for rank, r in enumerate(results, 1):
            snippet = r["text"][:200].replace("\n", " ")
            print(f"\n  #{rank} [{r['chunk_id']}]  pages={r['pages']}")
            print(f"       section: {r['section']}")
            print(f"       topics : {', '.join(r['topics'][:5])}")

            scores = []
            if "cosine_similarity" in r:
                scores.append(f"cosine={r['cosine_similarity']:.4f}")
            if "bm25_score" in r:
                scores.append(f"bm25={r['bm25_score']:.2f}")
            if "rrf_score" in r:
                scores.append(f"rrf={r['rrf_score']:.4f}")
            if "rerank_score" in r:
                scores.append(f"rerank={r['rerank_score']:.4f}")
            print(f"       scores : {' | '.join(scores)}")

            if diagnostic and "_diagnostic" in r:
                d = r["_diagnostic"]
                diag_parts = []
                if d["faiss_rank"]:
                    diag_parts.append(f"FAISS#{d['faiss_rank']}")
                if d["bm25_rank"]:
                    diag_parts.append(f"BM25#{d['bm25_rank']}")
                if d["fusion_rank"]:
                    diag_parts.append(f"RRF#{d['fusion_rank']}")
                if d["final_rank"]:
                    diag_parts.append(f"Final#{d['final_rank']}")
                print(f"       ranks  : {' → '.join(diag_parts)}")

            print(f"       snippet: {snippet!r}")

        return results


# ── CLI / demo ────────────────────────────────────────────────────────────────
def run_demo():
    retriever = ImprovedFAARetriever()

    sample_queries = [
        "What is foreign object damage in a turbine engine?",
        "What causes compressor performance degradation and contamination?",
        "What is the function of a magnetic chip detector in the oil system?",
        "Why is exhaust gas temperature (EGT) monitored during turbine operation?",
        "How does FADEC control fuel flow to a turbine engine?",
    ]

    print("=" * 70)
    print("IMPROVED FAA POWERPLANT RAG — RETRIEVAL DEMO")
    print("=" * 70)

    for q in sample_queries:
        retriever.search_with_display(q, top_k=3, mode="hybrid+rerank")
        print()


if __name__ == "__main__":
    run_demo()

