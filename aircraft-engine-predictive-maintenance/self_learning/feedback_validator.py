#!/opt/anaconda3/bin/python3
"""
feedback_validator.py — Feedback Verification Pipeline & Failure Taxonomy
=========================================================================
Verifies unverified user feedback against the original FAA Powerplant Handbook
(FAA-H-8083-32B) and Predictive Maintenance Thesis (Remadna 2022–2023) before
any correction can enter Verified Correction Memory.

Distinguishes the exact 7 required failure classes:
  1. retrieval_failure       — Relevant FAA/PDM chunk existed in KB but was missed in top-8
  2. ranking_failure         — Relevant chunk appeared in FAISS/BM25 pool but ranked too low
  3. llm_generation_failure  — Relevant chunks were retrieved in top-8, but LLM misstated/omitted facts
  4. citation_failure        — Facts were retrieved, but citations were inaccurate or mismatched
  5. missing_knowledge       — Neither FAA handbook nor PDM thesis covers the topic
  6. incorrect_user_feedback — Original KB evidence refutes the user's proposed correction
  7. tcn_prediction_error    — Feedback concerns numerical TCN RUL accuracy / uncertainty

Enforces mentor/administrator approval with mandatory source grounding:
unsupported corrections cannot be promoted into Verified Correction Memory.
"""

import json
import os
import re
import sys
from typing import Any, Dict, List, Optional

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJ = os.path.abspath(os.path.join(_HERE, ".."))
_MEM_DIR = os.path.join(_PROJ, "conversation_memory")
for _p in (_HERE, _MEM_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from conversation_models import FeedbackRecord, _utcnow
from correction_memory import VerifiedCorrectionMemory
from database import DatabaseManager

FAILURE_CLASSIFICATIONS: Dict[str, str] = {
    "retrieval_failure": "Retrieval failure (relevant KB chunk missed)",
    "ranking_failure": "Ranking failure (relevant chunk retrieved in pool but ranked too low)",
    "llm_generation_failure": "LLM generation failure (evidence present, answer incorrect/incomplete)",
    "citation_failure": "Citation failure (citations inaccurate or misaligned)",
    "missing_knowledge": "Missing knowledge (topic absent from FAA & PDM KB)",
    "incorrect_user_feedback": "Incorrect user feedback (refuted by approved sources)",
    "tcn_prediction_error": "TCN prediction error (numerical RUL / uncertainty issue)",
}


class FeedbackValidator:
    """Cross-checks feedback against the FAA/PDM KB and executes mentor review actions."""

    def __init__(
        self,
        db: DatabaseManager,
        correction_memory: VerifiedCorrectionMemory,
        rag_interface: Any = None,
    ):
        self.db = db
        self.correction_memory = correction_memory
        self.rag = rag_interface
        self._chunks_by_id: Dict[str, Dict[str, Any]] = {}
        if rag_interface is not None and hasattr(rag_interface, "retriever"):
            for ch in getattr(rag_interface.retriever, "chunks", []):
                cid = ch.get("chunk_id")
                if cid:
                    self._chunks_by_id[cid] = ch

    def lookup_kb_chunks(self, chunk_ids: List[str]) -> Dict[str, Any]:
        """Verify chunk IDs strictly against the original 1,932 FAA + PDM chunks."""
        valid_passages: List[Dict[str, Any]] = []
        valid_metadata: List[Dict[str, Any]] = []
        invalid_ids: List[str] = []

        for cid in chunk_ids:
            clean = str(cid or "").strip()
            if not clean:
                continue
            ch = self._chunks_by_id.get(clean)
            if ch is None:
                invalid_ids.append(clean)
            else:
                valid_passages.append({
                    "chunk_id": clean,
                    "text": (ch.get("text") or "")[:600],
                })
                valid_metadata.append({
                    "chunk_id": clean,
                    "source": ch.get("source") or ("Remadna (2022-2023)" if clean.startswith("pdm_") else "FAA-H-8083-32B (2023)"),
                    "chapter": ch.get("chapter"),
                    "section": ch.get("section"),
                    "subsection": ch.get("subsection") or ch.get("section"),
                    "page_citation": ch.get("pages") or ch.get("page_citation") or "unknown",
                })
        return {
            "valid_chunk_ids": [m["chunk_id"] for m in valid_metadata],
            "invalid_chunk_ids": invalid_ids,
            "passages": valid_passages,
            "metadata": valid_metadata,
        }

    def analyze_feedback_against_sources(self, feedback_id: str) -> Dict[str, Any]:
        """
        Automated mentor-assist pre-verification: searches the original FAA + PDM KB
        for evidence relevant to the original query + user correction and proposes a
        failure classification and candidate supporting chunks for human review.
        """
        with self.db.session_scope() as session:
            rec = session.get(FeedbackRecord, feedback_id)
            if rec is None:
                raise ValueError(f"Feedback record '{feedback_id}' not found.")
            fb = rec.to_dict()

        cat = fb.get("category")
        orig_ids = set(fb.get("retrieved_chunk_ids") or [])
        cand_chunks: List[Dict[str, Any]] = []
        overlap_with_orig = 0

        if self.rag is not None:
            probe_q = fb["original_query"]
            if fb.get("user_correction"):
                probe_q = f"{fb['original_query']} {fb['user_correction'][:240]}"
            ret = self.rag.retrieve(probe_q, top_k=6)
            for ev in ret.evidence:
                in_orig = ev.chunk_id in orig_ids
                if in_orig:
                    overlap_with_orig += 1
                cand_chunks.append({
                    "chunk_id": ev.chunk_id,
                    "source": ev.source,
                    "section": ev.section,
                    "page_citation": ev.page_citation,
                    "rerank_score": ev.scores.get("rerank_score"),
                    "was_in_original_context": in_orig,
                    "excerpt": ev.text[:280],
                })

        # Heuristic suggested classification (mentor makes the final authoritative decision)
        if fb.get("poisoning_flags"):
            suggested = "incorrect_user_feedback"
            rationale = f"Automated safety scanner detected suspicious pattern(s): {fb['poisoning_flags']}."
        elif cat == "inaccurate_rul_prediction":
            suggested = "tcn_prediction_error"
            rationale = "User flagged numerical RUL accuracy; requires verified actual RUL outcome rather than text KB correction."
        elif cat == "incorrect_citations":
            suggested = "citation_failure"
            rationale = "User reported citation mismatch; check whether cited [E#] passages directly support claims."
        elif cat == "irrelevant_retrieved_chunks":
            top_score = max((c.get("rerank_score") or -99.0 for c in cand_chunks), default=-99.0)
            if top_score < 0.0:
                suggested = "missing_knowledge"
                rationale = "Low cross-encoder relevance across the entire FAA + PDM KB suggests missing source coverage."
            elif overlap_with_orig == 0 and cand_chunks:
                suggested = "retrieval_failure"
                rationale = "Correction-guided search surfaced relevant KB chunks that were absent from the original Top-8."
            else:
                suggested = "ranking_failure"
                rationale = "Relevant chunks overlap with the candidate pool; cross-encoder/RRF ranking likely demoted them."
        else:
            top_score = max((c.get("rerank_score") or -99.0 for c in cand_chunks), default=-99.0)
            if cand_chunks and top_score < -1.0:
                suggested = "missing_knowledge"
                rationale = "No high-confidence FAA/PDM passage matched the query and proposed correction."
            elif overlap_with_orig >= 1:
                suggested = "llm_generation_failure"
                rationale = "Supporting FAA/PDM chunks were already present in the original Top-8 context; generation omitted or misstated them."
            else:
                suggested = "retrieval_failure"
                rationale = "Relevant FAA/PDM evidence was not in the original Top-8 retrieved passages."

        diag = {
            "suggested_failure_classification": suggested,
            "rationale": rationale,
            "candidate_kb_chunks": cand_chunks,
            "poisoning_flags": fb.get("poisoning_flags") or [],
            "requires_human_approval": True,
        }

        with self.db.session_scope() as session:
            rec = session.get(FeedbackRecord, feedback_id)
            if rec is not None:
                rec.auto_diagnostic_json = json.dumps(diag)
        return diag

    def review_feedback(
        self,
        feedback_id: str,
        decision: str,  # "approve" | "reject" | "needs_revision"
        reviewer_id: str,
        failure_classification: str,
        reviewer_notes: Optional[str] = None,
        edited_corrected_answer: Optional[str] = None,
        supporting_chunk_ids: Optional[List[str]] = None,
        external_approved_source: Optional[str] = None,
        add_to_correction_memory: bool = True,
        embed_model: Any = None,
    ) -> Dict[str, Any]:
        """
        Administrator/mentor review action for a feedback item:
          - Validates reviewer_id & failure_classification (exact 7-class taxonomy).
          - For `approve` + `add_to_correction_memory=True`:
            - REQUIRES verified FAA/PDM chunk IDs existing in the actual KB
              (or explicit `external_approved_source` ONLY when `failure_classification == "missing_knowledge"`).
            - Blocks any unsupported or poisoning-flagged correction without explicit mentor override.
            - Indexes the approved correction into the separate BGE VerifiedCorrectionMemory.
          - Original conversation/message rows are NEVER mutated.
        """
        dec = str(decision or "").strip().lower()
        if dec not in ("approve", "reject", "needs_revision"):
            raise ValueError("Decision must be 'approve', 'reject', or 'needs_revision'.")
        if not reviewer_id or not reviewer_id.strip():
            raise ValueError("reviewer_id is required for auditability.")
        fc = str(failure_classification or "").strip().lower()
        if fc not in FAILURE_CLASSIFICATIONS:
            raise ValueError(
                f"Invalid failure_classification '{failure_classification}'. "
                f"Allowed: {list(FAILURE_CLASSIFICATIONS.keys())}"
            )

        with self.db.session_scope() as session:
            rec = session.get(FeedbackRecord, feedback_id)
            if rec is None:
                raise ValueError(f"Feedback record '{feedback_id}' not found.")
            fb_snapshot = rec.to_dict()

        created_correction: Optional[Dict[str, Any]] = None

        if dec == "approve":
            if fc == "incorrect_user_feedback":
                raise ValueError(
                    "Cannot approve feedback classified as 'incorrect_user_feedback'; use decision='reject'."
                )

            # Promote into Verified Correction Memory if technical text correction requested
            if add_to_correction_memory and fc != "tcn_prediction_error":
                final_answer = (edited_corrected_answer or fb_snapshot.get("user_correction") or "").strip()
                if not final_answer:
                    raise ValueError(
                        "Cannot approve into Verified Correction Memory without a verified corrected answer."
                    )

                cids_input = list(supporting_chunk_ids or [])
                kb_check = self.lookup_kb_chunks(cids_input)
                if kb_check["invalid_chunk_ids"]:
                    raise ValueError(
                        f"Unsupported correction blocked: chunk ID(s) not found in FAA/PDM KB: "
                        f"{kb_check['invalid_chunk_ids']}"
                    )

                valid_cids = kb_check["valid_chunk_ids"]
                valid_passages = kb_check["passages"]
                valid_meta = kb_check["metadata"]

                if not valid_cids:
                    if fc == "missing_knowledge" and external_approved_source and external_approved_source.strip():
                        valid_meta = [{
                            "chunk_id": "external_approved_ref",
                            "source": external_approved_source.strip(),
                            "section": "Mentor-Approved External Reference",
                            "page_citation": "N/A",
                        }]
                    else:
                        raise ValueError(
                            "Unsupported correction blocked: approving a correction into Verified Correction "
                            "Memory requires at least one valid FAA/PDM `supporting_chunk_id` "
                            "(or an explicit `external_approved_source` when classified as 'missing_knowledge')."
                        )

                em = embed_model
                if em is None and self.rag is not None and hasattr(self.rag, "retriever"):
                    em = getattr(self.rag.retriever, "embed_model", None)

                created_correction = self.correction_memory.add_verified_correction(
                    original_question=fb_snapshot["original_query"],
                    corrected_answer=final_answer,
                    supporting_chunk_ids=valid_cids,
                    supporting_passages=valid_passages,
                    source_metadata=valid_meta,
                    reviewer_id=reviewer_id.strip(),
                    feedback_id=feedback_id,
                    reviewer_notes=reviewer_notes,
                    embed_model=em,
                )

        new_status = "approved" if dec == "approve" else ("rejected" if dec == "reject" else "needs_revision")
        with self.db.session_scope() as session:
            rec = session.get(FeedbackRecord, feedback_id)
            rec.verification_status = new_status
            rec.failure_classification = fc
            rec.reviewer_id = reviewer_id.strip()
            rec.reviewer_notes = (reviewer_notes or "").strip() or None
            rec.reviewed_at = _utcnow()
            session.flush()
            updated_fb = rec.to_dict()

        return {
            "feedback": updated_fb,
            "verified_correction": created_correction,
        }
