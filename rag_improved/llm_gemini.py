#!/opt/anaconda3/bin/python3
"""
llm_gemini.py — Grounded Gemini LLM Connected to AeroEngineRAGInterface
========================================================================
Connects Google Gemini (`google-genai`) to `AeroEngineRAGInterface` using:
  - Approved Configuration A (FAISS 60, BM25 60, RRF 20 [k=60, 0.5/0.5],
    MiniLM Cross-Encoder Top 8, Query Decomposition disabled by default).
  - Deterministic E1..E8 citation handling (`citation_validator.py`):
    Gemini cites temporary IDs `[E1]`..`[E8]`, which are validated and resolved
    programmatically into full source, chapter, section, subsection, and page
    citations. Invalid citations trigger one automatic regeneration or explicit
    unsupported-claim flagging — never silent substitution or stripping.
  - Final synthesis-aware system prompt (`prompts/final_system_prompt.md`).
"""

from dataclasses import asdict, dataclass, field
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from google import genai
from google.genai import types

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJ = os.path.abspath(os.path.join(_HERE, ".."))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from citation_validator import (
    build_evidence_map,
    build_regeneration_feedback,
    format_evidence_for_prompt,
    validate_and_resolve_citations,
)
from gemini_client import (
    DEFAULT_FALLBACK_MODELS,
    generate_content_with_retry,
    stream_content_with_retry,
)
from retriever_interface import (
    FROZEN_CONFIG_PATH,
    AeroEngineRAGInterface,
    EvidenceChunk,
    RetrievalResponse,
)

load_dotenv(os.path.join(_PROJ, ".env"))

DEFAULT_GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
FALLBACK_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash",
    "gemini-2.0-flash",
]

PROMPT_PATH = os.path.join(_HERE, "prompts", "final_system_prompt.md")
if os.path.exists(PROMPT_PATH):
    with open(PROMPT_PATH, "r", encoding="utf-8") as _pf:
        SYSTEM_INSTRUCTION = _pf.read().strip()
else:
    SYSTEM_INSTRUCTION = (
        "You are an Aero Engine Maintenance and Predictive Maintenance Research Assistant. "
        "Cite ONLY temporary identifiers [E1]..[E8] for every factual claim based strictly on the retrieved passages."
    )


@dataclass
class RAGAnswer:
    """Complete grounded RAG + Gemini LLM response with validated citations."""
    question: str
    answer: str
    model: str
    config_version: str
    retrieval_mode: str
    retrieval_latency_ms: float
    generation_latency_ms: float
    citations: List[Dict[str, Any]] = field(default_factory=list)
    evidence: List[EvidenceChunk] = field(default_factory=list)
    citation_validation: Dict[str, Any] = field(default_factory=dict)
    tokens: Dict[str, int] = field(default_factory=dict)
    raw_answer: str = ""

    def to_dict(self) -> Dict:
        return {
            "question": self.question,
            "answer": self.answer,
            "raw_answer": self.raw_answer,
            "model": self.model,
            "config_version": self.config_version,
            "retrieval_mode": self.retrieval_mode,
            "retrieval_latency_ms": self.retrieval_latency_ms,
            "generation_latency_ms": self.generation_latency_ms,
            "tokens": self.tokens,
            "citation_validation": self.citation_validation,
            "citations": self.citations,
            "evidence": [e.to_dict() for e in self.evidence],
        }


class AeroEngineRAGAssistant:
    """
    End-to-end Aero Engine RAG Assistant combining `AeroEngineRAGInterface`,
    deterministic `E1..E8` citation validation, and Google Gemini.
    """

    def __init__(
        self,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        rag_interface: Optional[AeroEngineRAGInterface] = None,
        config_path: str = FROZEN_CONFIG_PATH,
        enable_query_decomposition: Optional[bool] = None,
        verbose: bool = False,
    ):
        load_dotenv(os.path.join(_PROJ, ".env"))
        resolved_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not resolved_key:
            raise ValueError(
                "Missing GEMINI_API_KEY. Set GEMINI_API_KEY in the project .env file "
                "or pass api_key explicitly."
            )

        self.rag = rag_interface or AeroEngineRAGInterface(
            config_path=config_path,
            enable_query_decomposition=enable_query_decomposition,
            verbose=verbose,
        )
        cfg_gen_model = self.rag.config.get("raw", {}).get("generation", {}).get("default_model")
        self.model = model or cfg_gen_model or os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL
        self.client = genai.Client(
            api_key=resolved_key,
            http_options=types.HttpOptions(timeout=40_000),
        )

    def _generate_once(self, user_prompt: str, temperature: float, show_progress: bool = False):
        if show_progress:
            print(f"  [2/2] Generating answer with {self.model} (centralized retry enabled)...", flush=True)
        res = generate_content_with_retry(
            client=self.client,
            model=self.model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                temperature=temperature,
            ),
            fallback_models=FALLBACK_MODELS,
        )
        return res.text, res.model, res.tokens

    def answer(
        self,
        question: str,
        top_k: Optional[int] = None,
        temperature: float = 0.0,
        use_query_decomposition: Optional[bool] = None,
        show_progress: bool = False,
    ) -> RAGAnswer:
        """
        Retrieve top-k evidence chunks, label them E1..Ek, generate a grounded
        Gemini answer, validate citations (regenerating once if invalid), and
        resolve valid E-IDs into full source citations.
        """
        question = question.strip().strip('"').strip("'")
        if show_progress:
            print("  [1/2] Retrieving knowledge base passages...", flush=True)
        retrieval: RetrievalResponse = self.rag.retrieve(
            question,
            top_k=top_k,
            use_query_decomposition=use_query_decomposition,
        )

        ev_map = build_evidence_map(retrieval.evidence)
        context_block = format_evidence_for_prompt(ev_map)
        valid_id_list = ", ".join(ev_map.keys())

        user_prompt = (
            f"USER QUESTION:\n{retrieval.question}\n\n"
            f"RETRIEVED EVIDENCE PASSAGES ({valid_id_list}):\n"
            f"{context_block}\n\n"
            f"Answer strictly using the evidence above. Cite ONLY [{valid_id_list}] inline for every claim."
        )

        t0 = time.perf_counter()
        raw_text, used_model, toks = self._generate_once(user_prompt, temperature, show_progress=show_progress)
        val_res = validate_and_resolve_citations(raw_text, ev_map, flag_invalid=False)
        regenerated = False

        # If any invalid citation was detected, regenerate once with explicit correction feedback
        if not val_res.valid:
            regenerated = True
            fb = build_regeneration_feedback(val_res.invalid_citations, ev_map)
            retry_prompt = f"{user_prompt}\n\n{fb}"
            raw_text2, used_model, toks2 = self._generate_once(retry_prompt, temperature, show_progress=show_progress)
            toks = {
                "prompt_tokens": toks["prompt_tokens"] + toks2["prompt_tokens"],
                "output_tokens": toks["output_tokens"] + toks2["output_tokens"],
                "total_tokens": toks["total_tokens"] + toks2["total_tokens"],
            }
            raw_text = raw_text2
            val_res = validate_and_resolve_citations(raw_text, ev_map, flag_invalid=True)

        gen_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        citations = [
            {
                "rank": idx,
                "evidence_id": f"E{idx}",
                "chunk_id": ev.chunk_id,
                "source": ev.source,
                "chapter": f"Chapter {ev.chapter_number}: {ev.chapter}" if ev.chapter_number is not None else ev.chapter,
                "section": ev.section,
                "subsection": ev.subsection,
                "page_citation": ev.page_citation,
                "rerank_score": ev.scores.get("rerank_score"),
                "cited_in_answer": f"E{idx}" in val_res.cited_evidence_ids,
            }
            for idx, ev in enumerate(retrieval.evidence, 1)
        ]

        return RAGAnswer(
            question=retrieval.question,
            answer=val_res.resolved_text,
            raw_answer=raw_text,
            model=used_model,
            config_version=retrieval.config_version,
            retrieval_mode=retrieval.mode,
            retrieval_latency_ms=retrieval.latency_ms,
            generation_latency_ms=gen_ms,
            citations=citations,
            evidence=retrieval.evidence,
            citation_validation=val_res.summary_dict(regenerated=regenerated),
            tokens=toks,
        )

    def stream_answer(
        self,
        question: str,
        top_k: Optional[int] = None,
        temperature: float = 0.0,
        use_query_decomposition: Optional[bool] = None,
    ):
        """
        SSE-ready generator yielding:
          1. {'type': 'retrieval', ...}
          2. {'type': 'delta', 'text': '...'}  (live Gemini stream with [E#] IDs)
          3. {'type': 'resolved', 'answer': '...', 'citation_validation': {...}}
             (deterministically resolved full citations & validation status)
          4. {'type': 'done', 'model': '...', 'generation_latency_ms': ...}
        """
        question = question.strip().strip('"').strip("'")
        retrieval: RetrievalResponse = self.rag.retrieve(
            question, top_k=top_k, use_query_decomposition=use_query_decomposition
        )
        ev_map = build_evidence_map(retrieval.evidence)
        context_block = format_evidence_for_prompt(ev_map)
        valid_id_list = ", ".join(ev_map.keys())

        citations = [
            {
                "rank": idx,
                "evidence_id": f"E{idx}",
                "chunk_id": ev.chunk_id,
                "source": ev.source,
                "chapter": f"Chapter {ev.chapter_number}: {ev.chapter}" if ev.chapter_number is not None else ev.chapter,
                "section": ev.section,
                "subsection": ev.subsection,
                "page_citation": ev.page_citation,
                "rerank_score": ev.scores.get("rerank_score"),
            }
            for idx, ev in enumerate(retrieval.evidence, 1)
        ]

        yield {
            "type": "retrieval",
            "question": retrieval.question,
            "config_version": retrieval.config_version,
            "retrieval_mode": retrieval.mode,
            "retrieval_latency_ms": retrieval.latency_ms,
            "citations": citations,
            "evidence": [ev.to_dict() for ev in retrieval.evidence],
        }

        user_prompt = (
            f"USER QUESTION:\n{retrieval.question}\n\n"
            f"RETRIEVED EVIDENCE PASSAGES ({valid_id_list}):\n"
            f"{context_block}\n\n"
            f"Answer strictly using the evidence above. Cite ONLY [{valid_id_list}] inline for every claim."
        )

        t0 = time.perf_counter()
        used_model = self.model
        raw_full = ""
        cfg = types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=temperature,
        )
        for evt in stream_content_with_retry(
            client=self.client,
            model=self.model,
            contents=user_prompt,
            config=cfg,
            fallback_models=FALLBACK_MODELS,
        ):
            if evt["type"] in ("delta", "stream_reset"):
                yield evt
            elif evt["type"] == "stream_complete":
                raw_full = evt["text"]
                used_model = evt["model"]

        val_res = validate_and_resolve_citations(raw_full, ev_map, flag_invalid=True)
        if not val_res.valid and val_res.invalid_citations:
            fb = build_regeneration_feedback(val_res.invalid_citations, ev_map)
            retry_res = generate_content_with_retry(
                client=self.client,
                model=used_model,
                contents=f"{user_prompt}\n\n--- PREVIOUS DRAFT ---\n{raw_full}\n\n--- CORRECTION ---\n{fb}",
                config=cfg,
                fallback_models=FALLBACK_MODELS,
            )
            used_model = retry_res.model
            val_res = validate_and_resolve_citations(retry_res.text, ev_map, flag_invalid=True)
        gen_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        yield {
            "type": "resolved",
            "answer": val_res.resolved_text,
            "citation_validation": val_res.summary_dict(regenerated=False),
        }
        yield {
            "type": "done",
            "model": used_model,
            "generation_latency_ms": gen_ms,
        }


def _print_answer(res: RAGAnswer):
    print("\n" + "=" * 72)
    print(f"QUESTION : {res.question}")
    print(
        f"MODEL    : {res.model} | config={res.config_version} | "
        f"retrieve={res.retrieval_latency_ms:.0f}ms | generate={res.generation_latency_ms:.0f}ms | "
        f"cit_status={res.citation_validation.get('status')}"
    )
    print("=" * 72)
    print(f"\n{res.answer}\n")
    print("-" * 72)
    print("RETRIEVED EVIDENCE SOURCES:")
    for c in res.citations:
        mark = "*" if c.get("cited_in_answer") else " "
        score = f" (rerank={c['rerank_score']:.2f})" if c.get("rerank_score") is not None else ""
        print(f" {mark}[{c['evidence_id']}] {c['chunk_id']} | {c['source']} | {c['section']} | {c['page_citation']}{score}")
    print("=" * 72)


def _cli():
    import argparse

    parser = argparse.ArgumentParser(description="Aero Engine RAG Assistant (Gemini + Hybrid Retrieval)")
    parser.add_argument("question", nargs="?", default=None)
    parser.add_argument("--config", type=str, default=FROZEN_CONFIG_PATH)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--decompose", action="store_true", help="Enable optional experimental query decomposition")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--interactive", action="store_true")
    args = parser.parse_args()

    assistant = AeroEngineRAGAssistant(
        model=args.model,
        config_path=args.config,
        enable_query_decomposition=args.decompose,
        verbose=False,
    )

    if args.interactive:
        print("Aero Engine RAG Assistant (Research Prototype — type 'exit' or 'quit' to stop)")
        while True:
            try:
                q = input("\nQuestion> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not q or q.lower() in ("exit", "quit", "q"):
                break
            res = assistant.answer(q, top_k=args.top_k, temperature=args.temperature, show_progress=True)
            _print_answer(res)
        return

    question = args.question or "What is foreign object damage in a turbine engine?"
    res = assistant.answer(question, top_k=args.top_k, temperature=args.temperature, show_progress=not args.json)
    if args.json:
        print(json.dumps(res.to_dict(), indent=2))
    else:
        _print_answer(res)


if __name__ == "__main__":
    _cli()
