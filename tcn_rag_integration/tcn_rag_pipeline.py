#!/opt/anaconda3/bin/python3
"""
tcn_rag_pipeline.py — Unified Aero Engine TCN–RAG Diagnostic Pipeline & CLI
===========================================================================
End-to-end integration connecting:
  1. Retained Phase 2 Multi-Window TCN Ensemble (`TCNEnsemblePredictor`:
     TCN-40 [0.3458] + TCN-60 [0.6542], `ema_10`, calibrated 90%/95%
     uncertainty-scaled conformal intervals, causal C-MAPSS sensor drift).
  2. Promoted Configuration A Hybrid RAG (`AeroEngineRAGInterface`,
     `v2_combined_config_A_1932`: 1,932 FAA + PDM chunks, FAISS 60 + BM25 60
     -> RRF 20 [k=60, 0.5/0.5] -> MiniLM Cross-Encoder Top 8).
  3. Grounded Gemini 3.5 Flash-Lite generation with deterministic `E1..E8`
     citation validation (`citation_validator.py`) and explicit `[TCN Telemetry]`
     vs `[E#]` epistemic separation.

Research prototype — NOT a certified operational aircraft maintenance system.
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch
torch.set_num_threads(1)

from dataclasses import asdict, dataclass, field, replace
import json
import sys
import time
from typing import Any, Dict, Iterator, List, Optional, Tuple

from google.genai import types
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJ = os.path.abspath(os.path.join(_HERE, ".."))
_RAG_DIR = os.path.join(_PROJ, "rag_improved")
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
if _RAG_DIR not in sys.path:
    sys.path.insert(0, _RAG_DIR)

from citation_validator import (
    EvidenceEntry,
    build_evidence_map,
    build_regeneration_feedback,
    format_evidence_for_prompt,
    validate_and_resolve_citations,
)
from gemini_client import generate_content_with_retry, stream_content_with_retry
from llm_gemini import AeroEngineRAGAssistant
from query_builder import (
    DiagnosticQueryPlan,
    build_diagnostic_query_plan,
    format_telemetry_block,
)
from retriever_interface import EvidenceChunk
from tcn_predictor import TCNDiagnosticPrediction, TCNEnsemblePredictor

TCN_RAG_PROMPT_PATH = os.path.join(_HERE, "prompts", "tcn_rag_system_prompt.md")


def _load_tcn_rag_prompt() -> str:
    with open(TCN_RAG_PROMPT_PATH, "r", encoding="utf-8") as f:
        return f.read().strip()


TCN_RAG_SYSTEM_PROMPT = _load_tcn_rag_prompt()


@dataclass
class IntegratedDiagnosticResult:
    engine_id: int
    mode: str
    user_question: Optional[str]
    tcn_prediction: Dict[str, Any]
    query_plan: Dict[str, Any]
    advisory: str
    raw_advisory: str
    evidence: List[Dict[str, Any]] = field(default_factory=list)
    citations: List[Dict[str, Any]] = field(default_factory=list)
    citation_validation: Dict[str, Any] = field(default_factory=dict)
    source_counts: Dict[str, int] = field(default_factory=dict)
    model: str = ""
    rag_config_version: str = ""
    tcn_latency_ms: float = 0.0
    retrieval_latency_ms: float = 0.0
    llm_latency_ms: float = 0.0
    total_latency_ms: float = 0.0
    disclaimer: str = (
        "Research prototype decision-support output only — NOT a certified "
        "operational aircraft maintenance system, OEM Aircraft Maintenance "
        "Manual (AMM), or FAA airworthiness directive."
    )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _merge_balanced_evidence(
    primary_chunks: List[EvidenceChunk],
    secondary_chunks: List[EvidenceChunk],
    mode: str,
    top_k: int = 8,
) -> List[EvidenceChunk]:
    """
    Merge unique chunks retrieved by the unmodified frozen Configuration A
    pipeline across primary (FAA/user) and secondary (PDM/telemetry) queries.
    - Deduplicates by chunk_id, keeping the highest rerank_score.
    - In `auto_diagnostic` mode: preserves balanced cross-source coverage
      (at least 3 FAA + 2 PDM chunks when available) ranked by rerank score.
    - In `contextual_qa` mode: anchors the top 5 direct user-question chunks
      first, then fills remaining slots with highest-scoring unique chunks.
    """
    best_by_id: Dict[str, EvidenceChunk] = {}

    def _score(ch: EvidenceChunk) -> float:
        s = ch.scores.get("rerank_score") if isinstance(ch.scores, dict) else None
        return float(s) if s is not None else -1e9

    for ch in list(primary_chunks) + list(secondary_chunks):
        prev = best_by_id.get(ch.chunk_id)
        if prev is None or _score(ch) > _score(prev):
            best_by_id[ch.chunk_id] = ch

    if mode == "contextual_qa":
        selected: List[EvidenceChunk] = []
        seen = set()
        # Keep top direct hits for the user's explicit question
        anchor_n = min(max(top_k - 3, 1), len(primary_chunks))
        for ch in primary_chunks[:anchor_n]:
            if ch.chunk_id not in seen:
                selected.append(best_by_id[ch.chunk_id])
                seen.add(ch.chunk_id)
        # Fill remaining slots from the combined pool by rerank score
        remaining = sorted(
            [c for cid, c in best_by_id.items() if cid not in seen],
            key=_score,
            reverse=True,
        )
        for ch in remaining:
            if len(selected) >= top_k:
                break
            selected.append(ch)
            seen.add(ch.chunk_id)
    else:
        pool = sorted(best_by_id.values(), key=_score, reverse=True)
        faa_pool = [c for c in pool if c.chunk_id.startswith("faa_")]
        pdm_pool = [c for c in pool if c.chunk_id.startswith("pdm_")]

        selected = []
        seen = set()
        for ch in faa_pool[: min(3, top_k)]:
            selected.append(ch)
            seen.add(ch.chunk_id)
        for ch in pdm_pool[: min(2, max(0, top_k - len(selected)))]:
            if ch.chunk_id not in seen:
                selected.append(ch)
                seen.add(ch.chunk_id)
        for ch in pool:
            if len(selected) >= top_k:
                break
            if ch.chunk_id not in seen:
                selected.append(ch)
                seen.add(ch.chunk_id)

        # Final order by rerank score so E1..Ek reflects retrieval confidence
        selected.sort(key=_score, reverse=True)

    # Re-assign clean sequential ranks 1..k on copies preserving all metadata fields
    ranked: List[EvidenceChunk] = []
    for idx, ch in enumerate(selected[:top_k], 1):
        ranked.append(replace(ch, rank=idx, scores=dict(ch.scores)))
    return ranked


def _build_user_prompt(
    pred: TCNDiagnosticPrediction,
    ev_map: Dict[str, EvidenceEntry],
    user_question: Optional[str] = None,
) -> str:
    telemetry_block = format_telemetry_block(pred)
    evidence_block = format_evidence_for_prompt(ev_map)
    if user_question and user_question.strip():
        task_line = (
            f"ENGINEER QUESTION ABOUT ENGINE #{pred.engine_id}:\n"
            f"{user_question.strip()}\n\n"
            "Answer the engineer's question using the TCN Telemetry Input (`[TCN Telemetry]`) "
            "and the Retrieved Knowledge Base Evidence (`[E1]`..`[E8]`), following all grounding "
            "and epistemic separation rules."
        )
    else:
        task_line = (
            f"TASK: Generate a grounded predictive maintenance diagnostic advisory for Engine #{pred.engine_id} "
            "combining the live TCN Telemetry Input (`[TCN Telemetry]`) with the Retrieved Knowledge Base "
            "Evidence (`[E1]`..`[E8]`). Follow the recommended 5-section structure and all safety rules."
        )
    return (
        f"{telemetry_block}\n\n"
        f"RETRIEVED KNOWLEDGE BASE EVIDENCE (cite ONLY using [E1]..[E{len(ev_map)}]):\n\n"
        f"{evidence_block}\n\n"
        f"{task_line}"
    )


def _format_citations_list(
    ev_map: Dict[str, EvidenceEntry],
    cited_eids: List[str],
    citation_number_map: Optional[Dict[str, int]] = None,
) -> List[Dict[str, Any]]:
    cited_set = set(cited_eids)
    num_map = citation_number_map or {}
    return [
        {
            "evidence_id": eid,
            "citation_number": num_map.get(eid),
            "chunk_id": entry.chunk_id,
            "source": entry.source,
            "source_type": entry.source_type,
            "chapter_number": entry.chapter_number,
            "chapter": entry.chapter,
            "section": entry.section,
            "subsection": entry.subsection,
            "page_citation": entry.page_citation,
            "rerank_score": entry.rerank_score,
            "cited_in_answer": eid in cited_set,
            "text": entry.text,
        }
        for eid, entry in ev_map.items()
    ]


def _count_sources(evidence: List[EvidenceChunk]) -> Dict[str, int]:
    faa = sum(1 for e in evidence if e.chunk_id.startswith("faa_"))
    pdm = sum(1 for e in evidence if e.chunk_id.startswith("pdm_"))
    return {"faa": faa, "pdm": pdm, "total": len(evidence)}


class AeroEngineTCNRAGPipeline:
    """
    Unified TCN Prognostics + Grounded Hybrid RAG + Gemini Diagnostic Pipeline.
    Can share an already-initialized `AeroEngineRAGAssistant` (e.g., inside `web_chat.py`)
    to avoid duplicating BGE / FAISS / BM25 / MiniLM memory.
    """

    def __init__(
        self,
        predictor: Optional[TCNEnsemblePredictor] = None,
        rag_assistant: Optional[AeroEngineRAGAssistant] = None,
        verbose: bool = False,
    ):
        # Load FAISS/BGE RAG assistant before PyTorch TCN to prevent macOS OpenMP conflicts
        self.assistant = rag_assistant or AeroEngineRAGAssistant(verbose=verbose)
        self.predictor = predictor or TCNEnsemblePredictor()
        self.rag = self.assistant.rag
        self.client = self.assistant.client
        self.model = self.assistant.model
        self.system_prompt = TCN_RAG_SYSTEM_PROMPT

    def _retrieve_for_plan(
        self,
        plan: DiagnosticQueryPlan,
        top_k: int = 8,
    ) -> Tuple[List[EvidenceChunk], float]:
        t0 = time.perf_counter()
        if plan.mode == "contextual_qa":
            r1 = self.rag.retrieve(plan.faa_inspection_query, top_k=top_k)
            r2 = self.rag.retrieve(plan.pdm_prognostic_query, top_k=min(4, top_k))
            merged = _merge_balanced_evidence(r1.evidence, r2.evidence, mode="contextual_qa", top_k=top_k)
        else:
            r1 = self.rag.retrieve(plan.faa_inspection_query, top_k=top_k)
            r2 = self.rag.retrieve(plan.pdm_prognostic_query, top_k=top_k)
            merged = _merge_balanced_evidence(r1.evidence, r2.evidence, mode="auto_diagnostic", top_k=top_k)
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return merged, ms

    def _generate_and_validate(
        self,
        user_prompt: str,
        ev_map: Dict[str, EvidenceEntry],
        temperature: float = 0.0,
        max_output_tokens: int = 2048,
    ) -> Tuple[str, str, Dict[str, Any], float]:
        t0 = time.perf_counter()
        cfg = types.GenerateContentConfig(
            system_instruction=self.system_prompt,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        )
        res1 = generate_content_with_retry(
            client=self.client,
            model=self.model,
            contents=user_prompt,
            config=cfg,
        )
        raw_text = res1.text
        val = validate_and_resolve_citations(raw_text, ev_map, flag_invalid=True, citation_style="numbered")

        regenerated = False
        faa_flags = val.claim_support_assessment.get("faa_misattribution_flags") or []
        if (not val.valid and val.invalid_citations) or faa_flags:
            feedback = build_regeneration_feedback(val.invalid_citations, ev_map, faa_misattribution_flags=faa_flags)
            retry_prompt = (
                f"{user_prompt}\n\n"
                f"--- PREVIOUS DRAFT (CONTAINED INVALID CITATIONS) ---\n{raw_text}\n\n"
                f"--- CORRECTION INSTRUCTION ---\n{feedback}"
            )
            res2 = generate_content_with_retry(
                client=self.client,
                model=res1.model,
                contents=retry_prompt,
                config=cfg,
            )
            raw_text = res2.text
            val = validate_and_resolve_citations(raw_text, ev_map, flag_invalid=True, citation_style="numbered")
            regenerated = True

        llm_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        val_summary = val.summary_dict(regenerated=regenerated)
        return val.resolved_text, raw_text, val_summary, llm_ms

    def analyze_prediction(
        self,
        pred: TCNDiagnosticPrediction,
        user_question: Optional[str] = None,
        top_k: int = 8,
        temperature: float = 0.0,
        max_output_tokens: int = 2048,
    ) -> IntegratedDiagnosticResult:
        t_start = time.perf_counter()
        plan = build_diagnostic_query_plan(pred, user_question=user_question)
        evidence, ret_ms = self._retrieve_for_plan(plan, top_k=top_k)
        ev_map = build_evidence_map(evidence)
        user_prompt = _build_user_prompt(pred, ev_map, user_question=user_question)

        resolved_text, raw_text, val_summary, llm_ms = self._generate_and_validate(
            user_prompt=user_prompt,
            ev_map=ev_map,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        )
        total_ms = round((time.perf_counter() - t_start) * 1000.0 + pred.latency_ms, 2)

        return IntegratedDiagnosticResult(
            engine_id=pred.engine_id,
            mode=plan.mode,
            user_question=plan.user_question,
            tcn_prediction=pred.to_dict(),
            query_plan=plan.to_dict(),
            advisory=resolved_text,
            raw_advisory=raw_text,
            evidence=[e.to_dict() for e in evidence],
            citations=_format_citations_list(ev_map, val_summary["cited_evidence_ids"], val_summary.get("citation_number_map")),
            citation_validation=val_summary,
            source_counts=_count_sources(evidence),
            model=self.model,
            rag_config_version=str(self.rag.config.get("config_version", "unknown")),
            tcn_latency_ms=pred.latency_ms,
            retrieval_latency_ms=ret_ms,
            llm_latency_ms=llm_ms,
            total_latency_ms=total_ms,
        )

    def analyze_engine(
        self,
        engine_id: int,
        max_cycle: Optional[int] = None,
        user_question: Optional[str] = None,
        top_k: int = 8,
        temperature: float = 0.0,
        max_output_tokens: int = 2048,
    ) -> IntegratedDiagnosticResult:
        pred = self.predictor.predict_fd001_engine(
            engine_id=engine_id,
            max_cycle=max_cycle,
            include_trajectory=True,
        )
        return self.analyze_prediction(
            pred=pred,
            user_question=user_question,
            top_k=top_k,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        )

    def analyze_custom_dataframe(
        self,
        df: pd.DataFrame,
        engine_id: Optional[int] = None,
        max_cycle: Optional[int] = None,
        user_question: Optional[str] = None,
        top_k: int = 8,
        temperature: float = 0.0,
        dataset_source: str = "Uploaded Custom Telemetry CSV",
    ) -> IntegratedDiagnosticResult:
        pred = self.predictor.predict_dataframe(
            df_engine=df,
            engine_id=engine_id,
            max_cycle=max_cycle,
            include_trajectory=True,
            dataset_source=dataset_source,
        )
        return self.analyze_prediction(
            pred=pred,
            user_question=user_question,
            top_k=top_k,
            temperature=temperature,
        )

    def stream_analyze_engine(
        self,
        engine_id: int,
        max_cycle: Optional[int] = None,
        user_question: Optional[str] = None,
        top_k: int = 8,
        temperature: float = 0.0,
        max_output_tokens: int = 2048,
    ) -> Iterator[Dict[str, Any]]:
        """
        Streaming SSE generator for the web UI:
          1. {'type': 'tcn', 'tcn_prediction': ...}
          2. {'type': 'retrieval', 'query_plan': ..., 'citations': ..., 'evidence': ..., 'source_counts': ...}
          3. {'type': 'delta', 'text': ...}
          4. {'type': 'resolved', 'answer': ..., 'citation_validation': ..., 'citations': ...}
          5. {'type': 'done', 'tcn_latency_ms': ..., 'retrieval_latency_ms': ..., 'llm_latency_ms': ..., 'total_latency_ms': ...}
        """
        t_start = time.perf_counter()
        pred = self.predictor.predict_fd001_engine(
            engine_id=engine_id,
            max_cycle=max_cycle,
            include_trajectory=True,
        )
        yield {
            "type": "tcn",
            "tcn_prediction": pred.to_dict(),
            "tcn_latency_ms": pred.latency_ms,
        }

        plan = build_diagnostic_query_plan(pred, user_question=user_question)
        evidence, ret_ms = self._retrieve_for_plan(plan, top_k=top_k)
        ev_map = build_evidence_map(evidence)
        user_prompt = _build_user_prompt(pred, ev_map, user_question=user_question)

        yield {
            "type": "retrieval",
            "query_plan": plan.to_dict(),
            "citations": _format_citations_list(ev_map, []),
            "evidence": [e.to_dict() for e in evidence],
            "source_counts": _count_sources(evidence),
            "retrieval_latency_ms": ret_ms,
        }

        t_llm = time.perf_counter()
        cfg = types.GenerateContentConfig(
            system_instruction=self.system_prompt,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        )
        raw_text = ""
        used_model = self.model
        for evt in stream_content_with_retry(
            client=self.client,
            model=self.model,
            contents=user_prompt,
            config=cfg,
        ):
            if evt["type"] in ("delta", "stream_reset"):
                yield evt
            elif evt["type"] == "stream_complete":
                raw_text = evt["text"]
                used_model = evt["model"]

        val = validate_and_resolve_citations(raw_text, ev_map, flag_invalid=True, citation_style="numbered")
        regenerated = False
        faa_flags = val.claim_support_assessment.get("faa_misattribution_flags") or []
        if (not val.valid and val.invalid_citations) or faa_flags:
            feedback = build_regeneration_feedback(val.invalid_citations, ev_map, faa_misattribution_flags=faa_flags)
            retry_prompt = (
                f"{user_prompt}\n\n"
                f"--- PREVIOUS DRAFT (CONTAINED INVALID CITATIONS) ---\n{raw_text}\n\n"
                f"--- CORRECTION INSTRUCTION ---\n{feedback}"
            )
            res2 = generate_content_with_retry(
                client=self.client,
                model=used_model,
                contents=retry_prompt,
                config=cfg,
            )
            raw_text = res2.text
            val = validate_and_resolve_citations(raw_text, ev_map, flag_invalid=True, citation_style="numbered")
            regenerated = True

        llm_ms = round((time.perf_counter() - t_llm) * 1000.0, 2)
        total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        val_summary = val.summary_dict(regenerated=regenerated)

        yield {
            "type": "resolved",
            "answer": val.resolved_text,
            "citation_validation": val_summary,
            "citations": _format_citations_list(ev_map, val.cited_evidence_ids, val.citation_number_map),
        }
        yield {
            "type": "done",
            "model": self.model,
            "rag_config_version": str(self.rag.config.get("config_version", "unknown")),
            "tcn_latency_ms": pred.latency_ms,
            "retrieval_latency_ms": ret_ms,
            "llm_latency_ms": llm_ms,
            "total_latency_ms": total_ms,
        }


def _print_result(res: IntegratedDiagnosticResult) -> None:
    tp = res.tcn_prediction
    print("\n" + "=" * 78)
    print(
        f"ENGINE #{res.engine_id} | RISK: {tp['risk_level']} | "
        f"RUL: {tp['pred_rul_cycles']:.1f} cycles "
        f"(95% Conformal CI: [{tp['conformal_95_low']:.1f}, {tp['conformal_95_high']:.1f}])"
    )
    print(
        f"TCN-40={tp['pred_tcn40']:.1f} | TCN-60={tp['pred_tcn60']:.1f} | "
        f"MC std={tp['mc_std']:.2f} | Cycles={tp['observed_cycles']}/{tp['max_available_cycles']}"
    )
    print(
        f"Latency: TCN={res.tcn_latency_ms}ms | RAG={res.retrieval_latency_ms}ms | "
        f"LLM={res.llm_latency_ms}ms | Total={res.total_latency_ms}ms | "
        f"Citations: {res.citation_validation['status']} ({res.citation_validation['n_resolved']} resolved, "
        f"invalid={len(res.citation_validation['invalid_citations'])})"
    )
    print("Subsystems:", ", ".join(tp["affected_subsystems"]))
    print("=" * 78)
    print(f"\n{res.advisory}\n")
    print("-" * 78)
    print(f"RETRIEVED EVIDENCE ({res.source_counts['faa']} FAA + {res.source_counts['pdm']} PDM):")
    for c in res.citations:
        mark = "*" if c.get("cited_in_answer") else " "
        sc = f" (rerank={c['rerank_score']:.2f})" if c.get("rerank_score") is not None else ""
        print(f" {mark}[{c['evidence_id']}] {c['chunk_id']} | {c['source']} | {c['section']} | {c['page_citation']}{sc}")
    print("=" * 78)


def _cli():
    import argparse

    parser = argparse.ArgumentParser(description="Aero Engine TCN-RAG Integrated Diagnostic Pipeline")
    parser.add_argument("--engine", type=int, default=20, help="FD001 test engine ID (1..100)")
    parser.add_argument("--cycle", type=int, default=None, help="Optional cycle truncation for replay")
    parser.add_argument("--question", type=str, default=None, help="Optional specific engineer question")
    parser.add_argument("--top-k", type=int, default=8, help="Number of evidence passages (default 8)")
    parser.add_argument("--fleet-summary", action="store_true", help="Print FD001 fleet risk overview")
    parser.add_argument("--csv", type=str, default=None, help="Analyze custom C-MAPSS-format CSV file")
    parser.add_argument("--json", action="store_true", help="Output structured JSON")
    args = parser.parse_args()

    if args.fleet_summary:
        predictor = TCNEnsemblePredictor()
        fleet = predictor.get_fd001_fleet_summary()
        if args.json:
            print(json.dumps(fleet, indent=2))
            return
        print(f"Fleet: {fleet['dataset']} ({fleet['total_engines']} engines) | Model: {fleet['model_name']}")
        print("Risk Counts:", fleet["risk_counts"])
        print("\nTop 15 Most Urgent Engines (sorted by conservative 95% lower bound):")
        for e in fleet["engines"][:15]:
            print(
                f"  Engine #{e['engine_id']:3d} | Risk={e['risk_level']:8s} | "
                f"RUL={e['pred_rul_cycles']:5.1f} | 95% CI=[{e['conformal_95_low']:5.1f}, {e['conformal_95_high']:5.1f}] | "
                f"Cycles={e['observed_cycles']:3d}"
            )
        return

    pipe = AeroEngineTCNRAGPipeline()
    if args.csv:
        df = pd.read_csv(args.csv)
        res = pipe.analyze_custom_dataframe(
            df=df,
            engine_id=args.engine if "engine_id" in df.columns else None,
            max_cycle=args.cycle,
            user_question=args.question,
            top_k=args.top_k,
            dataset_source=os.path.basename(args.csv),
        )
    else:
        res = pipe.analyze_engine(
            engine_id=args.engine,
            max_cycle=args.cycle,
            user_question=args.question,
            top_k=args.top_k,
        )

    if args.json:
        print(json.dumps(res.to_dict(), indent=2))
    else:
        _print_result(res)


if __name__ == "__main__":
    _cli()
