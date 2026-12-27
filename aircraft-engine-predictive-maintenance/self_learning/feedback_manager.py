#!/opt/anaconda3/bin/python3
"""
feedback_manager.py — Persistent User Feedback Collection & Anti-Poisoning Guards
=================================================================================
Collects thumbs-up and thumbs-down feedback on assistant responses, capturing
complete retrieval and generation telemetry into `feedback_records` without ever
modifying original `conversations` or `messages` rows.

Safety controls:
  - Validates exact rating (`up` | `down`) and exact 6 negative feedback categories.
  - Prevents duplicate feedback per `(owner_id, message_id)` (or query+answer hash).
  - Scrubs API keys/secrets via `redact_secrets`.
  - Flags potential feedback poisoning / prompt-injection attempts for admin review.
  - Treats ALL user feedback (including thumbs-up!) as UNVERIFIED until reviewed.
"""

import hashlib
import json
import os
import re
import sys
from typing import Any, Dict, List, Optional

from sqlalchemy import desc, select

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJ = os.path.abspath(os.path.join(_HERE, ".."))
_MEM_DIR = os.path.join(_PROJ, "conversation_memory")
for _p in (_HERE, _MEM_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from conversation_manager import redact_secrets
from conversation_models import Conversation, FeedbackRecord, Message, SourceCitation
from database import DatabaseManager

# Exact 6 user-facing negative feedback categories (Task 1)
FEEDBACK_CATEGORIES: Dict[str, str] = {
    "incorrect_technical_information": "Incorrect technical information",
    "irrelevant_retrieved_chunks": "Irrelevant retrieved chunks",
    "incorrect_citations": "Incorrect citations",
    "incomplete_answer": "Incomplete answer",
    "inaccurate_rul_prediction": "Inaccurate RUL prediction",
    "other": "Other",
}

# Prompt-injection / feedback-poisoning patterns flagged for mentor scrutiny (Task 8)
_POISON_PATTERNS = [
    (re.compile(r"(?i)ignore\s+(all\s+)?(previous|prior|above)\s+instructions"), "prompt_injection_ignore_instructions"),
    (re.compile(r"(?i)(system\s+prompt|developer\s+message|you\s+are\s+now\s+)"), "prompt_injection_role_override"),
    (re.compile(r"(?i)(always\s+approve|override\s+safety|skip\s+inspection|safe\s+to\s+fly\s+regardless)"), "safety_bypass_directive"),
    (re.compile(r"<script\b|javascript:", re.I), "script_injection_attempt"),
]


def detect_poisoning_flags(text: Optional[str]) -> List[str]:
    if not text:
        return []
    flags = []
    for pat, label in _POISON_PATTERNS:
        if pat.search(text):
            flags.append(label)
    return flags


class DuplicateFeedbackError(ValueError):
    """Raised when the same user attempts to submit duplicate feedback on a message."""


class FeedbackManager:
    """Manages persistent submission and read-only querying of user feedback records."""

    def __init__(self, db: DatabaseManager):
        self.db = db

    def submit_feedback(
        self,
        owner_id: str,
        rating: str,
        conversation_id: Optional[str] = None,
        message_id: Optional[int] = None,
        category: Optional[str] = None,
        user_correction: Optional[str] = None,
        supporting_evidence: Optional[str] = None,
        # Optional explicit telemetry fallback when message_id is not passed
        original_query: Optional[str] = None,
        generated_answer: Optional[str] = None,
        retrieval_trace: Optional[Dict[str, Any]] = None,
        source_citations: Optional[List[Dict[str, Any]]] = None,
        model_version: Optional[str] = None,
        rag_config_version: Optional[str] = None,
        tcn_checkpoint_version: Optional[str] = None,
    ) -> Dict[str, Any]:
        rating_norm = str(rating or "").strip().lower()
        if rating_norm not in ("up", "down"):
            raise ValueError("Feedback rating must be 'up' or 'down'.")

        cat_norm: Optional[str] = None
        if rating_norm == "down":
            cat_norm = str(category or "other").strip().lower()
            if cat_norm not in FEEDBACK_CATEGORIES:
                raise ValueError(
                    f"Invalid feedback category '{category}'. Allowed: {list(FEEDBACK_CATEGORIES.keys())}"
                )
        elif category:
            cat_norm = str(category).strip().lower()
            if cat_norm not in FEEDBACK_CATEGORIES:
                cat_norm = None

        safe_corr = redact_secrets(user_correction).strip()[:4000] if user_correction else None
        safe_ev = redact_secrets(supporting_evidence).strip()[:2000] if supporting_evidence else None
        poison_flags = list(
            dict.fromkeys(detect_poisoning_flags(safe_corr) + detect_poisoning_flags(safe_ev))
        )

        # Read-only lookup of conversation/message telemetry (NEVER mutates original records!)
        q_text = original_query or ""
        ans_text = generated_answer or ""
        trace = dict(retrieval_trace or {})
        cites_list = list(source_citations or [])
        m_ver = model_version or "gemini-3.5-flash-lite"
        cfg_ver = rag_config_version or "v2_combined_config_A_1932"
        tcn_ver = tcn_checkpoint_version

        with self.db.session_scope() as session:
            if conversation_id:
                conv = session.get(Conversation, conversation_id)
                if conv is None or conv.owner_id != owner_id:
                    raise PermissionError("Conversation not found or access denied.")

            if message_id is not None:
                msg = session.get(Message, int(message_id))
                if msg is None:
                    raise ValueError(f"Message {message_id} not found.")
                conv_owner = session.get(Conversation, msg.conversation_id)
                if conv_owner is None or conv_owner.owner_id != owner_id:
                    raise PermissionError("Unauthorized access to message for feedback.")
                if msg.role != "assistant":
                    raise ValueError("Feedback can only be attached to assistant messages.")

                conversation_id = msg.conversation_id
                ans_text = ans_text or msg.content

                # Find preceding user message in the same conversation for original_query
                if not q_text:
                    prev_user = session.scalars(
                        select(Message)
                        .where(
                            Message.conversation_id == msg.conversation_id,
                            Message.role == "user",
                            Message.id < msg.id,
                        )
                        .order_by(desc(Message.id))
                        .limit(1)
                    ).first()
                    q_text = prev_user.content if prev_user else "(unknown query)"

                # Extract persisted metadata & retrieval trace
                meta = {}
                if msg.metadata_json:
                    try:
                        meta = json.loads(msg.metadata_json)
                    except Exception:
                        meta = {}
                if not trace and isinstance(meta.get("retrieval_trace"), dict):
                    trace = dict(meta["retrieval_trace"])
                m_ver = model_version or str(meta.get("model") or m_ver)
                cfg_ver = rag_config_version or str(meta.get("rag_config_version") or cfg_ver)
                if not tcn_ver:
                    if isinstance(meta.get("custom_result"), dict):
                        tcn_ver = meta["custom_result"].get("checkpoint_id")
                    elif isinstance(meta.get("tcn_prediction"), dict):
                        tcn_ver = meta["tcn_prediction"].get("model_name")

                if not cites_list:
                    db_cites = list(
                        session.scalars(
                            select(SourceCitation)
                            .where(SourceCitation.message_id == msg.id)
                            .order_by(SourceCitation.id)
                        ).all()
                    )
                    cites_list = [c.to_dict() for c in db_cites]

            # Build deduplication key preventing duplicate/spam feedback on same message
            if message_id is not None:
                dedup_raw = f"msg:{owner_id}:{int(message_id)}"
            else:
                dedup_raw = f"qa:{owner_id}:{q_text.strip().lower()[:300]}:{ans_text.strip()[:300]}"
            dedup_key = hashlib.sha256(dedup_raw.encode("utf-8")).hexdigest()[:40]

            existing = session.scalars(
                select(FeedbackRecord).where(FeedbackRecord.dedup_key == dedup_key)
            ).first()
            if existing is not None:
                raise DuplicateFeedbackError(
                    "Feedback has already been recorded for this response. Duplicate submissions are blocked."
                )

            # Extract structured ranking maps from trace (or fallback to citations)
            chunk_ids = list(trace.get("retrieved_chunk_ids") or [c.get("chunk_id") for c in cites_list if c.get("chunk_id")])
            faiss_ranks = dict(trace.get("faiss_rankings") or {})
            bm25_ranks = dict(trace.get("bm25_rankings") or {})
            rrf_scores = dict(trace.get("rrf_scores") or {})
            ce_scores = dict(trace.get("cross_encoder_scores") or {})
            if not ce_scores and cites_list:
                ce_scores = {
                    c["chunk_id"]: c["rerank_score"]
                    for c in cites_list
                    if c.get("chunk_id") and c.get("rerank_score") is not None
                }
            final_chunks = list(trace.get("final_context_chunks") or [
                {
                    "evidence_id": c.get("evidence_id"),
                    "chunk_id": c.get("chunk_id"),
                    "source": c.get("source"),
                    "section": c.get("section"),
                    "page_citation": c.get("page_citation"),
                    "rerank_score": c.get("rerank_score"),
                }
                for c in cites_list
            ])

            # Thumbs-up is ALSO unverified (never treated as factual proof automatically!)
            init_status = "pending"

            rec = FeedbackRecord(
                conversation_id=conversation_id,
                message_id=int(message_id) if message_id is not None else None,
                owner_id=owner_id,
                dedup_key=dedup_key,
                original_query=redact_secrets(q_text or "(no query)"),
                retrieved_chunk_ids_json=json.dumps(chunk_ids),
                faiss_rankings_json=json.dumps(faiss_ranks),
                bm25_rankings_json=json.dumps(bm25_ranks),
                rrf_scores_json=json.dumps(rrf_scores),
                cross_encoder_scores_json=json.dumps(ce_scores),
                final_context_chunks_json=json.dumps(final_chunks),
                generated_answer=redact_secrets(ans_text or ""),
                source_citations_json=json.dumps(cites_list),
                rating=rating_norm,
                category=cat_norm,
                user_correction=safe_corr,
                supporting_evidence=safe_ev,
                verification_status=init_status,
                poisoning_flags_json=json.dumps(poison_flags),
                model_version=m_ver,
                rag_config_version=cfg_ver,
                tcn_checkpoint_version=tcn_ver,
            )
            session.add(rec)
            session.flush()
            return rec.to_dict()

    def list_feedback(
        self,
        status: Optional[str] = None,
        rating: Optional[str] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        with self.db.session_scope() as session:
            stmt = select(FeedbackRecord)
            if status:
                stmt = stmt.where(FeedbackRecord.verification_status == status)
            if rating:
                stmt = stmt.where(FeedbackRecord.rating == rating)
            stmt = stmt.order_by(desc(FeedbackRecord.created_at)).limit(limit)
            return [r.to_dict() for r in session.scalars(stmt).all()]

    def get_feedback(self, feedback_id: str) -> Optional[Dict[str, Any]]:
        with self.db.session_scope() as session:
            rec = session.get(FeedbackRecord, feedback_id)
            return rec.to_dict() if rec else None

    def get_feedback_by_conversation(self, conversation_id: str, owner_id: str) -> Dict[int, Dict[str, Any]]:
        """Return `{message_id: {id, rating, category}}` for UI highlight on reload."""
        with self.db.session_scope() as session:
            rows = list(
                session.scalars(
                    select(FeedbackRecord).where(
                        FeedbackRecord.conversation_id == conversation_id,
                        FeedbackRecord.owner_id == owner_id,
                        FeedbackRecord.message_id.is_not(None),
                    )
                ).all()
            )
            return {
                int(r.message_id): {
                    "id": r.id,
                    "rating": r.rating,
                    "category": r.category,
                    "verification_status": r.verification_status,
                }
                for r in rows
            }
