#!/opt/anaconda3/bin/python3
"""
engine_context_manager.py — Session-Scoped Custom Engine Context & RAG Follow-Up
================================================================================
Manages uploaded custom engine prediction contexts strictly in-memory per user
session (no permanent disk persistence without explicit permission):
  - Multi-engine management within a session (store, list, switch active, clear).
  - Prediction history tracking per engine.
  - Compact structured context generation for Gemini (NEVER sends raw CSV rows).
  - Grounded follow-up Q&A via the unmodified promoted Configuration A RAG
    pipeline (`FAISS 60 + BM25 60 -> RRF 20 -> MiniLM Top 8 -> Gemini 3.5
    Flash-Lite` + deterministic `E1..E8` citation validation).
"""

from dataclasses import asdict, dataclass, field
import datetime
import os
import sys
import threading
import time
import uuid
from typing import Any, Dict, Iterator, List, Optional

from google.genai import types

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

CUSTOM_ENGINE_PROMPT_PATH = os.path.join(_HERE, "prompts", "custom_engine_rag_prompt.md")


def _load_custom_prompt() -> str:
    with open(CUSTOM_ENGINE_PROMPT_PATH, "r", encoding="utf-8") as f:
        return f.read().strip()


CUSTOM_ENGINE_SYSTEM_PROMPT = _load_custom_prompt()


@dataclass
class SessionEngineRecord:
    record_id: str
    display_label: str
    created_at: str
    updated_at: str
    latest_result: Dict[str, Any]
    prediction_history: List[Dict[str, Any]] = field(default_factory=list)

    def summary_dict(self) -> Dict[str, Any]:
        res = self.latest_result
        pred = res.get("prediction") or {}
        val = res.get("validation") or {}
        creds = res.get("credentials") or {}
        return {
            "record_id": self.record_id,
            "display_label": self.display_label,
            "engine_id": pred.get("engine_id") or val.get("selected_engine_id") or creds.get("engine_id"),
            "engine_model": creds.get("engine_model"),
            "data_source": creds.get("data_source", "simulated"),
            "checkpoint_id": res.get("checkpoint_id"),
            "success": bool(res.get("success")),
            "pred_rul_cycles": pred.get("pred_rul_cycles"),
            "current_cycle": pred.get("current_cycle") or val.get("selected_prediction_cycle"),
            "cycles_supplied": pred.get("cycles_supplied") or val.get("cycles_supplied"),
            "risk_level": pred.get("risk_level"),
            "distribution_status": val.get("distribution_status"),
            "compatibility_tier": val.get("compatibility_tier"),
            "history_count": len(self.prediction_history),
            "updated_at": self.updated_at,
        }


def build_structured_llm_context(result_dict: Dict[str, Any]) -> str:
    """
    Build a concise, structured text context from a `CustomEnginePredictionResult`
    dictionary for Gemini. NEVER includes raw time-series CSV tables.
    """
    creds = result_dict.get("credentials") or {}
    val = result_dict.get("validation") or {}
    pred = result_dict.get("prediction")
    ckpt = result_dict.get("checkpoint_info") or {}
    trends = result_dict.get("sensor_trends") or []
    limitations = result_dict.get("limitations") or []

    lines: List[str] = [
        "=== STRUCTURED CUSTOM ENGINE CONTEXT (COMPACT SUMMARY — NO RAW CSV) ===",
        "--- 1. Optional Engine Credentials (Identification Only — NOT fed into TCN) ---",
    ]
    cred_pairs = [
        ("Engine ID (credential)", creds.get("engine_id")),
        ("Engine Model", creds.get("engine_model")),
        ("Manufacturer", creds.get("manufacturer")),
        ("Engine Type", creds.get("engine_type")),
        ("Manufacturing Year", creds.get("manufacturing_year")),
        ("Total Operating Hours", creds.get("total_operating_hours")),
        ("Total Operating Cycles", creds.get("total_operating_cycles")),
        ("Last Maintenance Date", creds.get("last_maintenance_date")),
        ("Last Overhaul Date", creds.get("last_overhaul_date")),
        ("Known Fault Info", creds.get("known_fault_info")),
        ("Declared Data Source", creds.get("data_source", "simulated")),
    ]
    non_empty_creds = [f"  {k}: {v}" for k, v in cred_pairs if v is not None and str(v).strip() != ""]
    lines.extend(non_empty_creds if non_empty_creds else ["  (No optional credentials entered)"])

    lines.append("--- 2. Model Checkpoint & TCN Numerical Prediction ---")
    lines.append(
        f"  Checkpoint Used: {result_dict.get('checkpoint_id')} — {ckpt.get('display_name', '')}"
    )
    lines.append(f"  Training Dataset Scope: {ckpt.get('dataset_trained', 'NASA C-MAPSS FD001')}")

    if result_dict.get("success") and pred:
        unc = pred.get("uncertainty") or {}
        lines.append(f"  Selected Engine ID (in telemetry): #{pred.get('engine_id')}")
        lines.append(
            f"  Current Operating Cycle: {pred.get('current_cycle')} "
            f"(Historical cycles supplied: {pred.get('cycles_supplied')} / max available: {pred.get('max_cycle_available')})"
        )
        lines.append(
            f"  TCN Predicted RUL: {pred.get('pred_rul_cycles')} {pred.get('rul_unit', 'operating cycles')} "
            f"(capped-{pred.get('rul_cap', 125)} display: {pred.get('pred_rul_capped')} cycles)"
        )
        lines.append(f"  Member Predictions: {pred.get('member_predictions')}")
        ens_agg = pred.get("ensemble_aggregation")
        if isinstance(ens_agg, dict) and ens_agg.get("calculation_str"):
            lines.append(f"  Ensemble Formula: {ens_agg.get('formula')} -> {ens_agg.get('calculation_str')}")
            lines.append(f"  Calibration: {ens_agg.get('uncertainty_formula')}")
        ec_pol = pred.get("early_cycle_policy")
        if isinstance(ec_pol, dict):
            lines.append(
                f"  Early-Cycle Policy: trained >= {ec_pol.get('min_supported_cycles', 30)} cyc "
                f"(30-{int(ec_pol.get('full_window_cycles', 60)) - 1} pre-padded; >={ec_pol.get('full_window_cycles', 60)} full); "
                "cycles 1-29 excluded as unsupported."
            )
        if pred.get("degradation_slope_per_cycle") is not None:
            lines.append(
                f"  Recent Predicted-RUL Trajectory Slope: {pred['degradation_slope_per_cycle']:+.4f} RUL cycles/op cycle"
            )
        lines.append(f"  Prototype Risk Tier (NOT an FAA limit): {pred.get('risk_level')} — {pred.get('risk_rationale')}")
        if unc.get("calibrated"):
            lines.append(
                f"  Calibrated 90% Conformal Interval: [{unc.get('conformal_90_low')}, {unc.get('conformal_90_high')}] cycles"
            )
            lines.append(
                f"  Calibrated 95% Conformal Interval: [{unc.get('conformal_95_low')}, {unc.get('conformal_95_high')}] cycles "
                f"(width={unc.get('conformal_95_width')}, MC std={unc.get('mc_std')})"
            )
        else:
            lines.append(f"  Uncertainty Status: NOT CALIBRATED — {unc.get('note')}")
    else:
        lines.append("  TCN Predicted RUL: WITHHELD (No prediction generated because validation or OOD checks failed).")

    lines.append("--- 3. Input Validation & Out-of-Distribution (OOD) Assessment ---")
    lines.append(
        f"  Structural Status: {val.get('structural_status')} | "
        f"Data Quality: {val.get('data_quality_status')} | "
        f"Distribution Status: {val.get('distribution_status')} | "
        f"Overall Tier: {val.get('compatibility_tier')}"
    )
    if val.get("uses_trained_prepadding"):
        lines.append(f"  Pre-padding Note: {val.get('prepadding_note')}")
    if val.get("unit_conversions"):
        lines.append(f"  Unit Conversions Applied: {'; '.join(val['unit_conversions'])}")
    dist = val.get("distribution_assessment")
    if isinstance(dist, dict):
        lines.append(
            f"  Distribution Metrics: op_cond_compatible={dist.get('operating_condition_compatible')}, "
            f"Mahalanobis mean={dist.get('maha_mean')}, p95={dist.get('maha_p95')}, "
            f"max|z|={dist.get('cont_max_abs_z')}, out_of_range_frac={dist.get('out_of_range_fraction')}"
        )
        if dist.get("trigger_reasons"):
            lines.append("  OOD / Distribution Warnings: " + " | ".join(dist["trigger_reasons"]))
    if val.get("errors"):
        lines.append("  Validation Errors: " + " | ".join(val["errors"]))
    if val.get("warnings"):
        lines.append("  Validation Warnings: " + " | ".join(val["warnings"][:5]))

    lines.append("--- 4. Directly Observed Sensor Trends (Statistical Drift Only — NOT Proof of Physical Fault or TCN Importance) ---")
    if trends:
        for t in trends[:6]:
            lines.append(
                f"  - {t['sensor']} ({t['symbol']} — {t['description']}, {t['unit']} | {t['subsystem']}): "
                f"init={t['initial_mean']} -> recent={t['recent_mean']} "
                f"(delta={t['delta']:+.4f}, z_drift={t['z_drift']:+.2f}, {t['direction']}, {t['severity']})"
            )
    else:
        lines.append("  (No sensor trend summary available)")

    xai_attr = result_dict.get("model_attribution")
    lines.append("--- 5. Model-Derived XAI Attribution (TCN Sensitivity ONLY — NOT Fault Proof/Probability) ---")
    if isinstance(xai_attr, dict) and xai_attr.get("top_sensors_ablation"):
        top_str = "; ".join(
            f"{s['feature']}({s['symbol']}): {s['attribution_signed']:+.2f}c ({s['relative_share_pct']}%)"
            for s in xai_attr["top_sensors_ablation"][:5]
        )
        lines.append(f"  Coupled Ablation (IG ρ={xai_attr.get('ablation_vs_ig_spearman_rho')}): {top_str}")
        lines.append(
            f"  Drift vs XAI: top_drift={xai_attr.get('top_drift_sensor')}, top_xai={xai_attr.get('top_xai_sensor')}, "
            f"ρ(XAI,|z|)={xai_attr.get('drift_vs_xai_spearman_rho')}"
        )
    else:
        lines.append("  (Not computed — do NOT fabricate importance or equate highest drift with top TCN feature)")

    lines.append("--- 6. Explicit Prediction Limitations ---")
    for lim in limitations:
        lines.append(f"  - {lim}")
    lines.append("=== END STRUCTURED CUSTOM ENGINE CONTEXT ===")
    return "\n".join(lines)


class EngineSessionManager:
    """
    Thread-safe in-memory session store for Custom Engine RUL Prediction.
    Engine data is NEVER written to permanent disk storage.
    """

    def __init__(self, max_sessions: int = 100):
        self._lock = threading.Lock()
        self._sessions: Dict[str, Dict[str, Any]] = {}
        self._max_sessions = max_sessions

    def _ensure_session(self, session_id: str) -> Dict[str, Any]:
        if session_id not in self._sessions:
            if len(self._sessions) >= self._max_sessions:
                oldest = next(iter(self._sessions))
                del self._sessions[oldest]
            self._sessions[session_id] = {
                "active_record_id": None,
                "records": {},  # record_id -> SessionEngineRecord
            }
        return self._sessions[session_id]

    def store_result(
        self,
        session_id: str,
        result_dict: Dict[str, Any],
        record_id: Optional[str] = None,
    ) -> SessionEngineRecord:
        now = datetime.datetime.now().isoformat(timespec="seconds")
        pred = result_dict.get("prediction") or {}
        val = result_dict.get("validation") or {}
        creds = result_dict.get("credentials") or {}

        eid = pred.get("engine_id") or val.get("selected_engine_id") or creds.get("engine_id") or "custom"
        model_tag = f" ({creds['engine_model']})" if creds.get("engine_model") else ""
        ckpt_tag = result_dict.get("checkpoint_id", "fd001_ensemble_v2")
        rid = record_id or f"eng_{eid}_{ckpt_tag}"
        label = f"Engine #{eid}{model_tag} [{ckpt_tag}]"

        # Compact history entry (never stores full sensor histories)
        hist_entry = {
            "timestamp": now,
            "checkpoint_id": ckpt_tag,
            "success": bool(result_dict.get("success")),
            "current_cycle": pred.get("current_cycle") or val.get("selected_prediction_cycle"),
            "cycles_supplied": pred.get("cycles_supplied") or val.get("cycles_supplied"),
            "pred_rul_cycles": pred.get("pred_rul_cycles"),
            "conformal_95_low": (pred.get("uncertainty") or {}).get("conformal_95_low"),
            "conformal_95_high": (pred.get("uncertainty") or {}).get("conformal_95_high"),
            "risk_level": pred.get("risk_level"),
            "distribution_status": val.get("distribution_status"),
        }

        with self._lock:
            sess = self._ensure_session(session_id)
            existing: Optional[SessionEngineRecord] = sess["records"].get(rid)
            if existing is not None:
                existing.latest_result = result_dict
                existing.display_label = label
                existing.updated_at = now
                existing.prediction_history.append(hist_entry)
                rec = existing
            else:
                rec = SessionEngineRecord(
                    record_id=rid,
                    display_label=label,
                    created_at=now,
                    updated_at=now,
                    latest_result=result_dict,
                    prediction_history=[hist_entry],
                )
                sess["records"][rid] = rec
            sess["active_record_id"] = rid
            return rec

    def get_active_record(
        self, session_id: str, record_id: Optional[str] = None
    ) -> Optional[SessionEngineRecord]:
        with self._lock:
            sess = self._sessions.get(session_id)
            if not sess:
                return None
            rid = record_id or sess.get("active_record_id")
            if not rid:
                return None
            return sess["records"].get(rid)

    def select_active(self, session_id: str, record_id: str) -> Optional[SessionEngineRecord]:
        with self._lock:
            sess = self._sessions.get(session_id)
            if not sess or record_id not in sess["records"]:
                return None
            sess["active_record_id"] = record_id
            return sess["records"][record_id]

    def get_session_summary(self, session_id: str) -> Dict[str, Any]:
        with self._lock:
            sess = self._sessions.get(session_id)
            if not sess:
                return {"session_id": session_id, "active_record_id": None, "engines": []}
            return {
                "session_id": session_id,
                "active_record_id": sess["active_record_id"],
                "engines": [r.summary_dict() for r in sess["records"].values()],
            }

    def remove_engine(self, session_id: str, record_id: str) -> bool:
        with self._lock:
            sess = self._sessions.get(session_id)
            if not sess or record_id not in sess["records"]:
                return False
            del sess["records"][record_id]
            if sess["active_record_id"] == record_id:
                sess["active_record_id"] = next(iter(sess["records"]), None)
            return True

    def clear_session(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)


class CustomEngineRAGChat:
    """
    Answers follow-up questions about a session's active custom engine using
    the unmodified frozen Configuration A RAG pipeline (`AeroEngineRAGAssistant`).
    """

    def __init__(self, rag_assistant: Any, session_manager: EngineSessionManager):
        self.assistant = rag_assistant
        self.rag = rag_assistant.rag
        self.client = rag_assistant.client
        self.model = rag_assistant.model
        self.sessions = session_manager
        self.system_prompt = CUSTOM_ENGINE_SYSTEM_PROMPT

    def _build_prompt_and_retrieve(
        self,
        session_id: str,
        question: str,
        record_id: Optional[str] = None,
        top_k: int = 8,
    ):
        rec = self.sessions.get_active_record(session_id, record_id=record_id)
        if rec is None:
            raise ValueError(
                "No custom engine prediction is active in this session. Upload a CSV or enter "
                "historical cycles and run prediction first."
            )

        _mem_dir = os.path.join(_PROJ, "conversation_memory")
        if _mem_dir not in sys.path:
            sys.path.insert(0, _mem_dir)
        from contextual_query_rewriter import rewrite_query_with_context

        pred_d = rec.latest_result.get("prediction") or {}
        ctx_for_rw = {
            "engine_id": pred_d.get("engine_id") or (rec.latest_result.get("validation") or {}).get("selected_engine_id"),
            "selected_cycle": pred_d.get("current_cycle"),
            "sensor_trends": rec.latest_result.get("sensor_trends") or [],
        }
        pred_for_rw = {"success": bool(rec.latest_result.get("success")), "pred_rul_cycles": pred_d.get("pred_rul_cycles")}
        rw = rewrite_query_with_context(question.strip(), active_engine_ctx=ctx_for_rw, active_prediction=pred_for_rw)

        t0 = time.perf_counter()
        # Use the UNMODIFIED frozen Configuration A hybrid retrieval pipeline (single rewritten query)
        ret = self.rag.retrieve(rw.rewritten_query, top_k=top_k)
        ret_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        ev_map = build_evidence_map(ret.evidence)
        context_block = build_structured_llm_context(rec.latest_result)
        evidence_block = format_evidence_for_prompt(ev_map)
        guidance_block = (
            f"=== CONTEXTUAL INTERPRETATION & GROUNDING GUIDANCE ===\n{rw.guidance_note_for_llm}\n=== END GUIDANCE ===\n\n"
            if rw.guidance_note_for_llm
            else ""
        )

        user_prompt = (
            f"{context_block}\n\n"
            f"RETRIEVED KNOWLEDGE BASE EVIDENCE (cite ONLY using [E1]..[E{len(ev_map)}]):\n\n"
            f"{evidence_block}\n\n"
            f"{guidance_block}"
            f"USER FOLLOW-UP QUESTION:\n{question.strip()}\n\n"
            "Answer directly and accurately using `[Custom Engine Context]` for the engine's "
            "actual TCN output/trends and `[E1]`..`[E8]` for technical knowledge from the retrieved "
            "passages. ALWAYS keep `[Custom Engine Context]` and `[E#]` in separate brackets separated by a space."
        )
        return rec, ret, ev_map, user_prompt, ret_ms

    def answer_followup(
        self,
        session_id: str,
        question: str,
        record_id: Optional[str] = None,
        top_k: int = 8,
        temperature: float = 0.0,
        max_output_tokens: int = 1800,
    ) -> Dict[str, Any]:
        rec, ret, ev_map, user_prompt, ret_ms = self._build_prompt_and_retrieve(
            session_id=session_id, question=question, record_id=record_id, top_k=top_k
        )
        t_llm = time.perf_counter()
        cfg = types.GenerateContentConfig(
            system_instruction=self.system_prompt,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        )
        res1 = generate_content_with_retry(
            client=self.client, model=self.model, contents=user_prompt, config=cfg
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
                client=self.client, model=res1.model, contents=retry_prompt, config=cfg
            )
            raw_text = res2.text
            val = validate_and_resolve_citations(raw_text, ev_map, flag_invalid=True, citation_style="numbered")
            regenerated = True

        llm_ms = round((time.perf_counter() - t_llm) * 1000.0, 2)
        cited_set = set(val.cited_evidence_ids)
        citations = [
            {
                "evidence_id": eid,
                "citation_number": val.citation_number_map.get(eid),
                "chunk_id": e.chunk_id,
                "source": e.source,
                "source_type": e.source_type,
                "section": e.section,
                "page_citation": e.page_citation,
                "rerank_score": e.rerank_score,
                "cited_in_answer": eid in cited_set,
                "text": e.text,
            }
            for eid, e in ev_map.items()
        ]
        return {
            "session_id": session_id,
            "record_id": rec.record_id,
            "engine_summary": rec.summary_dict(),
            "question": question,
            "answer": val.resolved_text,
            "evidence": [e.to_dict() for e in ret.evidence],
            "citations": citations,
            "citation_validation": val.summary_dict(regenerated=regenerated),
            "model": self.model,
            "rag_config_version": self.rag.config.get("config_version"),
            "retrieval_latency_ms": ret_ms,
            "llm_latency_ms": llm_ms,
        }

    def stream_answer_followup(
        self,
        session_id: str,
        question: str,
        record_id: Optional[str] = None,
        top_k: int = 8,
        temperature: float = 0.0,
        max_output_tokens: int = 1800,
    ) -> Iterator[Dict[str, Any]]:
        rec, ret, ev_map, user_prompt, ret_ms = self._build_prompt_and_retrieve(
            session_id=session_id, question=question, record_id=record_id, top_k=top_k
        )
        yield {
            "type": "retrieval",
            "record_id": rec.record_id,
            "engine_summary": rec.summary_dict(),
            "evidence": [e.to_dict() for e in ret.evidence],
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
            client=self.client, model=self.model, contents=user_prompt, config=cfg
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
                client=self.client, model=used_model, contents=retry_prompt, config=cfg
            )
            raw_text = res2.text
            val = validate_and_resolve_citations(raw_text, ev_map, flag_invalid=True, citation_style="numbered")
            regenerated = True

        llm_ms = round((time.perf_counter() - t_llm) * 1000.0, 2)
        yield {
            "type": "resolved",
            "answer": val.resolved_text,
            "citation_validation": val.summary_dict(regenerated=regenerated),
        }
        yield {
            "type": "done",
            "model": self.model,
            "retrieval_latency_ms": ret_ms,
            "llm_latency_ms": llm_ms,
        }
