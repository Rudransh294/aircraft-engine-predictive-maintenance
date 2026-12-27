"""
retriever_interface.py — Clean, Versioned Retrieval Interface for LLM & TCN Integration
=======================================================================================
Provides a typed interface (`AeroEngineRAGInterface`) that loads a versioned RAG
configuration JSON (supporting both legacy `retrieval_config_frozen.json` and
structured Config A `selected_rag_config.json` / `configs/active_rag_config.json`)
and returns structured evidence chunks with full source, chapter, section,
subsection, and page metadata.

Preserves selective query decomposition as an optional experimental feature
(`enable_query_decomposition=False` by default).
"""

from dataclasses import asdict, dataclass, field
import json
import os
import pickle
import sys
import time
from typing import Dict, List, Optional

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJ = os.path.abspath(os.path.join(_HERE, ".."))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from query_rag_improved import ImprovedFAARetriever

# Active promoted research prototype config (rollback via configs/switch_rag_config.py --activate v1)
ACTIVE_CONFIG_PATH = os.path.join(_HERE, "configs", "active_rag_config.json")
LEGACY_FAA_CONFIG_PATH = os.path.join(_HERE, "processed", "retrieval_config_frozen.json")
FROZEN_CONFIG_PATH = ACTIVE_CONFIG_PATH if os.path.exists(ACTIVE_CONFIG_PATH) else LEGACY_FAA_CONFIG_PATH


def _resolve_repo_path(path_str: Optional[str]) -> Optional[str]:
    if not path_str:
        return None
    if os.path.isabs(path_str):
        return path_str
    cand_proj = os.path.join(_PROJ, path_str)
    if os.path.exists(cand_proj):
        return cand_proj
    return os.path.join(_HERE, path_str)


@dataclass
class EvidenceChunk:
    """A single retrieved evidence passage (FAA Powerplant Handbook or PDM Thesis)."""
    rank: int
    chunk_id: str
    text: str
    source: str
    chapter_number: Optional[int]
    chapter: Optional[str]
    section: Optional[str]
    pdf_page_start: Optional[int]
    pdf_page_end: Optional[int]
    printed_page_start: Optional[str]
    printed_page_end: Optional[str]
    page_citation: str
    scores: Dict[str, Optional[float]] = field(default_factory=dict)
    subsection: Optional[str] = None

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class RetrievalResponse:
    """Structured retrieval output ready for downstream LLM consumption."""
    question: str
    config_version: str
    mode: str
    latency_ms: float
    evidence: List[EvidenceChunk]
    decomposed: bool = False
    subqueries: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            "question": self.question,
            "config_version": self.config_version,
            "mode": self.mode,
            "latency_ms": self.latency_ms,
            "decomposed": self.decomposed,
            "subqueries": self.subqueries,
            "evidence": [e.to_dict() for e in self.evidence],
        }

    def format_context_for_llm(self) -> str:
        """
        Format retrieved evidence into a citation-preserving context block
        with full source, chapter, section, subsection, and page metadata.
        """
        blocks = []
        for ev in self.evidence:
            sub_str = f" | Subsection: {ev.subsection}" if (ev.subsection and ev.subsection != ev.section) else ""
            header = (
                f"[{ev.rank}] {ev.chunk_id} | {ev.source} | "
                f"Chapter {ev.chapter_number}: {ev.chapter} | "
                f"Section: {ev.section}{sub_str} | {ev.page_citation}"
            )
            blocks.append(f"{header}\n{ev.text}")
        return "\n\n---\n\n".join(blocks)


class AeroEngineRAGInterface:
    """
    Retrieval facade supporting both legacy FAA-only configs and promoted
    combined FAA+PDM Config A (`FAISS 60, BM25 60, RRF 20 [k=60, 0.5/0.5], Top 8`).
    """

    def __init__(
        self,
        config_path: str = FROZEN_CONFIG_PATH,
        enable_query_decomposition: Optional[bool] = None,
        verbose: bool = False,
    ):
        self.config_path = config_path
        if os.path.exists(config_path):
            with open(config_path, "r", encoding="utf-8") as f:
                raw_cfg = json.load(f)
        else:
            raw_cfg = {}

        # Normalize either flat (v4) or nested (`knowledge_base` + `retrieval`) config schemas
        kb = raw_cfg.get("knowledge_base", {})
        ret_cfg = raw_cfg.get("retrieval", {})

        self.config = {
            "config_version": raw_cfg.get("config_version", "default_fallback"),
            "mode": ret_cfg.get("mode", raw_cfg.get("mode", "hybrid+rerank")),
            "faiss_top_k": int(ret_cfg.get("faiss_top_k", raw_cfg.get("candidates", 20))),
            "bm25_top_k": int(ret_cfg.get("bm25_top_k", raw_cfg.get("candidates", 20))),
            "rrf_top_k": int(ret_cfg.get("rrf_top_k", raw_cfg.get("candidates", 20))),
            "top_k_default": int(ret_cfg.get("final_top_k", raw_cfg.get("top_k_default", 5))),
            "faiss_weight": float(ret_cfg.get("faiss_weight", raw_cfg.get("faiss_weight", 0.5))),
            "bm25_weight": float(ret_cfg.get("bm25_weight", raw_cfg.get("bm25_weight", 0.5))),
            "rrf_k": int(ret_cfg.get("rrf_k", raw_cfg.get("rrf_k", 60))),
            "rrf_anchor_weight": float(ret_cfg.get("rrf_anchor_weight", raw_cfg.get("rrf_anchor_weight", 0.0))),
            "embed_model": ret_cfg.get("embed_model", raw_cfg.get("embed_model", "BAAI/bge-base-en-v1.5")),
            "rerank_model": ret_cfg.get("rerank_model", raw_cfg.get("rerank_model", "cross-encoder/ms-marco-MiniLM-L-6-v2")),
            "chunks_file": kb.get("chunks_file", raw_cfg.get("chunks_file", "rag_improved/processed/final_chunks.json")),
            "faiss_index_file": kb.get("faiss_index_file", raw_cfg.get("faiss_index_file", "rag_improved/processed/faa_index_bge.faiss")),
            "bm25_index_file": kb.get("bm25_index_file", raw_cfg.get("bm25_index_file", "rag_improved/processed/bm25_index.pkl")),
            "enable_query_decomposition": (
                bool(enable_query_decomposition)
                if enable_query_decomposition is not None
                else bool(ret_cfg.get("enable_query_decomposition", False))
            ),
            "raw": raw_cfg,
        }

        index_path = _resolve_repo_path(self.config["faiss_index_file"])
        chunks_path = _resolve_repo_path(self.config["chunks_file"])
        bm25_path = _resolve_repo_path(self.config["bm25_index_file"])

        load_reranker = "rerank" in self.config["mode"]
        self.retriever = ImprovedFAARetriever(
            index_path=index_path,
            chunks_path=chunks_path,
            embed_model=self.config["embed_model"],
            rerank_model=self.config["rerank_model"],
            load_reranker=load_reranker,
            verbose=verbose,
        )

        # Load aligned saved BM25 index if available for the configured KB
        if bm25_path and os.path.exists(bm25_path):
            try:
                with open(bm25_path, "rb") as f:
                    payload = pickle.load(f)
                saved_bm25 = payload.get("bm25") if isinstance(payload, dict) else payload
                saved_ids = payload.get("chunk_ids") if isinstance(payload, dict) else None
                cur_ids = [c.get("chunk_id") for c in self.retriever.chunks]
                if saved_bm25 is not None and getattr(saved_bm25, "corpus_size", None) == len(cur_ids) and (saved_ids is None or saved_ids == cur_ids):
                    self.retriever.bm25 = saved_bm25
            except Exception:
                pass

        # Optional experimental query decomposer (disabled by default)
        self._decomposer = None
        if self.config["enable_query_decomposition"]:
            qd_dir = os.path.join(_HERE, "pdm_integration", "query_decomposition")
            if qd_dir not in sys.path:
                sys.path.insert(0, qd_dir)
            from query_decomposition import SelectiveQueryDecomposer
            self._decomposer = SelectiveQueryDecomposer()

    def retrieve(
        self,
        question: str,
        top_k: Optional[int] = None,
        use_query_decomposition: Optional[bool] = None,
    ) -> RetrievalResponse:
        """
        Retrieve top-ranked evidence chunks for a user question using the configured
        hybrid RAG pipeline.
        """
        k = int(top_k) if top_k is not None else int(self.config["top_k_default"])
        mode = self.config["mode"]
        do_decomp = (
            bool(use_query_decomposition)
            if use_query_decomposition is not None
            else bool(self.config["enable_query_decomposition"])
        )

        t0 = time.perf_counter()
        decomposed = False
        subqueries: List[str] = []

        if do_decomp:
            qd_dir = os.path.join(_HERE, "pdm_integration", "query_decomposition")
            if qd_dir not in sys.path:
                sys.path.insert(0, qd_dir)
            from query_decomposition import SelectiveQueryDecomposer, retrieve_with_selective_decomposition
            decomposer = self._decomposer or SelectiveQueryDecomposer()
            qd_out = retrieve_with_selective_decomposition(
                self.retriever,
                decomposer,
                question,
                faiss_k=self.config["faiss_top_k"],
                bm25_k=self.config["bm25_top_k"],
                rrf_pool=self.config["rrf_top_k"],
                rrf_k=self.config["rrf_k"],
                w_dense=self.config["faiss_weight"],
                final_k=k,
            )
            decomposed = qd_out["decomposed"]
            subqueries = qd_out["subqueries"]
            raw_results = []
            for item in qd_out["final_items"][:k]:
                ch = item["chunk"]
                raw_results.append({
                    "chunk_id": ch.get("chunk_id"),
                    "text": ch.get("text", ""),
                    "source": ch.get("source", "Unknown Source"),
                    "chapter_number": ch.get("chapter_number"),
                    "chapter": ch.get("chapter"),
                    "section": ch.get("section"),
                    "subsection": ch.get("subsection"),
                    "pdf_page_start": ch.get("pdf_page_start"),
                    "pdf_page_end": ch.get("pdf_page_end"),
                    "printed_page_start": ch.get("printed_page_start"),
                    "printed_page_end": ch.get("printed_page_end"),
                    "pages": ch.get("pages", "unknown"),
                    "cosine_similarity": item.get("cosine_similarity"),
                    "bm25_score": item.get("bm25_score"),
                    "rrf_score": item.get("rrf_score"),
                    "rerank_score": item.get("rerank_score"),
                    "similarity_score": item.get("rerank_score", item.get("rrf_score")),
                })
        else:
            raw_results = self.retriever.search(
                query=question,
                top_k=k,
                mode=mode,
                candidates=self.config["rrf_top_k"],
                faiss_k=self.config["faiss_top_k"],
                bm25_k=self.config["bm25_top_k"],
                faiss_weight=self.config["faiss_weight"],
                bm25_weight=self.config["bm25_weight"],
                rrf_k=self.config["rrf_k"],
                rrf_anchor_weight=self.config["rrf_anchor_weight"],
                diagnostic=True,
            )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        evidence: List[EvidenceChunk] = []
        for idx, r in enumerate(raw_results, 1):
            evidence.append(
                EvidenceChunk(
                    rank=idx,
                    chunk_id=r["chunk_id"],
                    text=r["text"],
                    source=r.get("source", "FAA-H-8083-32B (2023)"),
                    chapter_number=r.get("chapter_number"),
                    chapter=r.get("chapter"),
                    section=r.get("section"),
                    subsection=r.get("subsection") or r.get("section"),
                    pdf_page_start=r.get("pdf_page_start"),
                    pdf_page_end=r.get("pdf_page_end"),
                    printed_page_start=r.get("printed_page_start"),
                    printed_page_end=r.get("printed_page_end"),
                    page_citation=r.get("pages", "unknown"),
                    scores={
                        "faiss_cosine": r.get("cosine_similarity"),
                        "faiss_rank": r.get("faiss_rank"),
                        "bm25_score": r.get("bm25_score"),
                        "bm25_rank": r.get("bm25_rank"),
                        "rrf_score": r.get("rrf_score"),
                        "rrf_rank": r.get("rrf_rank"),
                        "rerank_score": r.get("rerank_score"),
                        "final_score": r.get("similarity_score"),
                    },
                )
            )

        return RetrievalResponse(
            question=question.strip(),
            config_version=self.config.get("config_version", "unknown"),
            mode=mode,
            latency_ms=latency_ms,
            evidence=evidence,
            decomposed=decomposed,
            subqueries=subqueries,
        )


def _cli():
    import argparse

    parser = argparse.ArgumentParser(description="Aero Engine RAG Retrieval Interface")
    parser.add_argument("question", nargs="?", default=None)
    parser.add_argument("--config", type=str, default=FROZEN_CONFIG_PATH)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--decompose", action="store_true", help="Enable optional experimental query decomposition")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--context", action="store_true")
    args = parser.parse_args()

    question = args.question or "What is foreign object damage in a turbine engine?"
    rag = AeroEngineRAGInterface(config_path=args.config, enable_query_decomposition=args.decompose, verbose=False)
    resp = rag.retrieve(question, top_k=args.top_k)

    if args.json:
        print(json.dumps(resp.to_dict(), indent=2))
        return
    if args.context:
        print(resp.format_context_for_llm())
        return

    print("=" * 72)
    print(f"QUESTION : {resp.question}")
    print(f"CONFIG   : {resp.config_version} | mode={resp.mode} | decomp={resp.decomposed} | latency={resp.latency_ms:.1f} ms")
    print("=" * 72)
    for ev in resp.evidence:
        print(f"\n#{ev.rank} [{ev.chunk_id}] {ev.source} | {ev.page_citation}")
        print(f"   Section : {ev.section} | Subsection: {ev.subsection}")
        print(f"   Text    : {ev.text[:260].replace(chr(10), ' ')}...")


if __name__ == "__main__":
    _cli()
