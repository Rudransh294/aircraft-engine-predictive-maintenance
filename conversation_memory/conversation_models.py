#!/opt/anaconda3/bin/python3
"""
conversation_models.py — SQLAlchemy 2.0 ORM Models for Persistent Chat Memory
=============================================================================
Defines normalized relational tables:
  1. conversations          — Unique ID, owner, title, timestamps, active context pointers
  2. messages               — Role, content, timestamp, token estimate, structured UI metadata
  3. attachments            — Sanitized filename, type, SHA-256 hash, private path, PDF index dir
  4. engine_contexts        — Saved TCN engine credentials, checkpoint, validation, OOD & sensor trends
  5. tcn_predictions        — Exact saved numerical RUL, conformal intervals, trajectories & histories
  6. source_citations       — Per-message resolved FAA/PDM citations with chunk IDs, sections & pages
  7. conversation_summaries — Token-budget rolling summaries + deterministic numerical key facts
  8. schema_versions        — Idempotent migration version tracking
"""

import datetime
import json
import uuid
from typing import Any, Dict, Optional

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def _utcnow() -> datetime.datetime:
    return datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)


def _new_uuid() -> str:
    return uuid.uuid4().hex


def _safe_json_loads(raw: Optional[str], default: Any = None) -> Any:
    if not raw:
        return default
    try:
        return json.loads(raw)
    except Exception:
        return default


class Base(DeclarativeBase):
    pass


class SchemaVersion(Base):
    __tablename__ = "schema_versions"

    version: Mapped[int] = mapped_column(Integer, primary_key=True)
    description: Mapped[str] = mapped_column(String(255), nullable=False)
    applied_at: Mapped[datetime.datetime] = mapped_column(DateTime, default=_utcnow, nullable=False)


class Conversation(Base):
    __tablename__ = "conversations"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_new_uuid)
    owner_id: Mapped[str] = mapped_column(String(128), nullable=False, default="local_default", index=True)
    title: Mapped[str] = mapped_column(String(200), nullable=False, default="New chat")
    title_is_custom: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime.datetime] = mapped_column(DateTime, default=_utcnow, nullable=False)
    updated_at: Mapped[datetime.datetime] = mapped_column(DateTime, default=_utcnow, onupdate=_utcnow, nullable=False, index=True)
    is_archived: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    active_engine_context_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    active_attachment_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)

    messages: Mapped[list["Message"]] = relationship(
        "Message", back_populates="conversation", cascade="all, delete-orphan", order_by="Message.id"
    )
    attachments: Mapped[list["Attachment"]] = relationship(
        "Attachment", back_populates="conversation", cascade="all, delete-orphan", order_by="Attachment.uploaded_at"
    )
    engine_contexts: Mapped[list["EngineContext"]] = relationship(
        "EngineContext", back_populates="conversation", cascade="all, delete-orphan", order_by="EngineContext.updated_at"
    )
    predictions: Mapped[list["TCNPrediction"]] = relationship(
        "TCNPrediction", back_populates="conversation", cascade="all, delete-orphan", order_by="TCNPrediction.predicted_at"
    )
    citations: Mapped[list["SourceCitation"]] = relationship(
        "SourceCitation", back_populates="conversation", cascade="all, delete-orphan"
    )
    summaries: Mapped[list["ConversationSummary"]] = relationship(
        "ConversationSummary", back_populates="conversation", cascade="all, delete-orphan", order_by="ConversationSummary.id"
    )

    __table_args__ = (
        Index("ix_conversations_owner_updated", "owner_id", "updated_at"),
    )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "owner_id": self.owner_id,
            "title": self.title,
            "title_is_custom": bool(self.title_is_custom),
            "created_at": self.created_at.isoformat() + "Z",
            "updated_at": self.updated_at.isoformat() + "Z",
            "is_archived": bool(self.is_archived),
            "active_engine_context_id": self.active_engine_context_id,
            "active_attachment_id": self.active_attachment_id,
        }


class Message(Base):
    __tablename__ = "messages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    conversation_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False, index=True
    )
    role: Mapped[str] = mapped_column(String(24), nullable=False)  # "user" | "assistant" | "system"
    content: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime.datetime] = mapped_column(DateTime, default=_utcnow, nullable=False)
    token_estimate: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    metadata_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    conversation: Mapped["Conversation"] = relationship("Conversation", back_populates="messages")
    citations: Mapped[list["SourceCitation"]] = relationship(
        "SourceCitation", back_populates="message", cascade="all, delete-orphan", order_by="SourceCitation.id"
    )

    def to_dict(self, include_citations: bool = True) -> Dict[str, Any]:
        out = {
            "id": self.id,
            "conversation_id": self.conversation_id,
            "role": self.role,
            "content": self.content,
            "created_at": self.created_at.isoformat() + "Z",
            "token_estimate": self.token_estimate,
            "metadata": _safe_json_loads(self.metadata_json, {}),
        }
        if include_citations:
            out["citations"] = [c.to_dict() for c in self.citations]
        return out


class Attachment(Base):
    __tablename__ = "attachments"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_new_uuid)
    conversation_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False, index=True
    )
    owner_id: Mapped[str] = mapped_column(String(128), nullable=False, default="local_default", index=True)
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    file_type: Mapped[str] = mapped_column(String(16), nullable=False)  # "pdf" | "csv"
    storage_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    index_dir: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    file_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    page_count: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    chunk_count: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    persist_raw_data: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    processing_status: Mapped[str] = mapped_column(String(32), nullable=False, default="ready")
    uploaded_at: Mapped[datetime.datetime] = mapped_column(DateTime, default=_utcnow, nullable=False)
    metadata_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    conversation: Mapped["Conversation"] = relationship("Conversation", back_populates="attachments")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "conversation_id": self.conversation_id,
            "original_filename": self.original_filename,
            "file_type": self.file_type,
            "has_stored_file": bool(self.storage_path),
            "has_pdf_index": bool(self.index_dir),
            "file_hash": self.file_hash,
            "file_size_bytes": self.file_size_bytes,
            "page_count": self.page_count,
            "chunk_count": self.chunk_count,
            "persist_raw_data": bool(self.persist_raw_data),
            "processing_status": self.processing_status,
            "uploaded_at": self.uploaded_at.isoformat() + "Z",
            "metadata": _safe_json_loads(self.metadata_json, {}),
        }


class EngineContext(Base):
    __tablename__ = "engine_contexts"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_new_uuid)
    conversation_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False, index=True
    )
    attachment_id: Mapped[Optional[str]] = mapped_column(
        String(64), ForeignKey("attachments.id", ondelete="SET NULL"), nullable=True
    )
    engine_id: Mapped[int] = mapped_column(Integer, nullable=False)
    engine_label: Mapped[str] = mapped_column(String(200), nullable=False)
    source_kind: Mapped[str] = mapped_column(String(32), nullable=False)  # "fd001_fleet" | "custom_csv" | "manual_entry"
    dataset_or_checkpoint: Mapped[str] = mapped_column(String(128), nullable=False)
    model_version: Mapped[str] = mapped_column(String(160), nullable=False)
    selected_cycle: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    cycles_supplied: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    credentials_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    validation_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    distribution_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    sensor_trends_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    limitations_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime.datetime] = mapped_column(DateTime, default=_utcnow, nullable=False)
    updated_at: Mapped[datetime.datetime] = mapped_column(DateTime, default=_utcnow, onupdate=_utcnow, nullable=False)

    conversation: Mapped["Conversation"] = relationship("Conversation", back_populates="engine_contexts")
    predictions: Mapped[list["TCNPrediction"]] = relationship(
        "TCNPrediction", back_populates="engine_context", cascade="all, delete-orphan", order_by="TCNPrediction.predicted_at"
    )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "conversation_id": self.conversation_id,
            "attachment_id": self.attachment_id,
            "engine_id": self.engine_id,
            "engine_label": self.engine_label,
            "source_kind": self.source_kind,
            "dataset_or_checkpoint": self.dataset_or_checkpoint,
            "model_version": self.model_version,
            "selected_cycle": self.selected_cycle,
            "cycles_supplied": self.cycles_supplied,
            "credentials": _safe_json_loads(self.credentials_json, {}),
            "validation": _safe_json_loads(self.validation_json, {}),
            "distribution": _safe_json_loads(self.distribution_json, {}),
            "sensor_trends": _safe_json_loads(self.sensor_trends_json, []),
            "limitations": _safe_json_loads(self.limitations_json, []),
            "is_active": bool(self.is_active),
            "created_at": self.created_at.isoformat() + "Z",
            "updated_at": self.updated_at.isoformat() + "Z",
        }


class TCNPrediction(Base):
    __tablename__ = "tcn_predictions"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_new_uuid)
    conversation_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False, index=True
    )
    engine_context_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("engine_contexts.id", ondelete="CASCADE"), nullable=False, index=True
    )
    engine_id: Mapped[int] = mapped_column(Integer, nullable=False)
    checkpoint_id: Mapped[str] = mapped_column(String(128), nullable=False)
    model_version: Mapped[str] = mapped_column(String(160), nullable=False)
    selected_cycle: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    cycles_supplied: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    success: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    pred_rul_cycles: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    pred_rul_capped: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    rul_unit: Mapped[str] = mapped_column(String(32), nullable=False, default="operating cycles")
    uncertainty_calibrated: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    mc_std: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    conformal_90_low: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    conformal_90_high: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    conformal_95_low: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    conformal_95_high: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    risk_level: Mapped[Optional[str]] = mapped_column(String(24), nullable=True)
    degradation_slope: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    member_predictions_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    rul_trajectory_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    rul_changes_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    sensor_histories_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    predicted_at: Mapped[datetime.datetime] = mapped_column(DateTime, default=_utcnow, nullable=False)

    conversation: Mapped["Conversation"] = relationship("Conversation", back_populates="predictions")
    engine_context: Mapped["EngineContext"] = relationship("EngineContext", back_populates="predictions")

    def to_dict(self, include_series: bool = False) -> Dict[str, Any]:
        out = {
            "id": self.id,
            "conversation_id": self.conversation_id,
            "engine_context_id": self.engine_context_id,
            "engine_id": self.engine_id,
            "checkpoint_id": self.checkpoint_id,
            "model_version": self.model_version,
            "selected_cycle": self.selected_cycle,
            "cycles_supplied": self.cycles_supplied,
            "success": bool(self.success),
            "pred_rul_cycles": self.pred_rul_cycles,
            "pred_rul_capped": self.pred_rul_capped,
            "rul_unit": self.rul_unit,
            "uncertainty_calibrated": bool(self.uncertainty_calibrated),
            "mc_std": self.mc_std,
            "conformal_90_low": self.conformal_90_low,
            "conformal_90_high": self.conformal_90_high,
            "conformal_95_low": self.conformal_95_low,
            "conformal_95_high": self.conformal_95_high,
            "risk_level": self.risk_level,
            "degradation_slope": self.degradation_slope,
            "member_predictions": _safe_json_loads(self.member_predictions_json, {}),
            "predicted_at": self.predicted_at.isoformat() + "Z",
        }
        if include_series:
            out["rul_trajectory"] = _safe_json_loads(self.rul_trajectory_json, [])
            out["rul_changes"] = _safe_json_loads(self.rul_changes_json, [])
            out["sensor_histories"] = _safe_json_loads(self.sensor_histories_json, {})
        return out


class SourceCitation(Base):
    __tablename__ = "source_citations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    conversation_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False, index=True
    )
    message_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("messages.id", ondelete="CASCADE"), nullable=False, index=True
    )
    evidence_id: Mapped[str] = mapped_column(String(16), nullable=False)
    chunk_id: Mapped[str] = mapped_column(String(64), nullable=False)
    source: Mapped[str] = mapped_column(String(255), nullable=False)
    chapter: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    section: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    subsection: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    page_citation: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    rerank_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    cited_in_answer: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    excerpt: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    conversation: Mapped["Conversation"] = relationship("Conversation", back_populates="citations")
    message: Mapped["Message"] = relationship("Message", back_populates="citations")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "evidence_id": self.evidence_id,
            "chunk_id": self.chunk_id,
            "source": self.source,
            "chapter": self.chapter,
            "section": self.section,
            "subsection": self.subsection,
            "page_citation": self.page_citation,
            "rerank_score": self.rerank_score,
            "cited_in_answer": bool(self.cited_in_answer),
            "text": self.excerpt or "",
        }


class ConversationSummary(Base):
    __tablename__ = "conversation_summaries"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    conversation_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False, index=True
    )
    summary_text: Mapped[str] = mapped_column(Text, nullable=False)
    covered_up_to_message_id: Mapped[int] = mapped_column(Integer, nullable=False)
    messages_covered: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    key_facts_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime.datetime] = mapped_column(DateTime, default=_utcnow, nullable=False)

    conversation: Mapped["Conversation"] = relationship("Conversation", back_populates="summaries")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "conversation_id": self.conversation_id,
            "summary_text": self.summary_text,
            "covered_up_to_message_id": self.covered_up_to_message_id,
            "messages_covered": self.messages_covered,
            "key_facts": _safe_json_loads(self.key_facts_json, {}),
            "created_at": self.created_at.isoformat() + "Z",
        }


# ── Self-Improving Learning Framework Tables (Schema v2, Additive Only) ──────

class FeedbackRecord(Base):
    """
    Stores user feedback and full retrieval telemetry linked to a message/conversation
    without modifying any existing conversation or message records.
    """
    __tablename__ = "feedback_records"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_new_uuid)
    conversation_id: Mapped[Optional[str]] = mapped_column(
        String(64), ForeignKey("conversations.id", ondelete="SET NULL"), nullable=True, index=True
    )
    message_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("messages.id", ondelete="SET NULL"), nullable=True, index=True
    )
    owner_id: Mapped[str] = mapped_column(String(128), nullable=False, default="local_default", index=True)
    dedup_key: Mapped[str] = mapped_column(String(128), nullable=False, unique=True, index=True)
    original_query: Mapped[str] = mapped_column(Text, nullable=False)
    retrieved_chunk_ids_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    faiss_rankings_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    bm25_rankings_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    rrf_scores_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    cross_encoder_scores_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    final_context_chunks_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    generated_answer: Mapped[str] = mapped_column(Text, nullable=False)
    source_citations_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    rating: Mapped[str] = mapped_column(String(16), nullable=False)  # "up" | "down"
    category: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    user_correction: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    supporting_evidence: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    verification_status: Mapped[str] = mapped_column(String(32), nullable=False, default="pending", index=True)
    failure_classification: Mapped[Optional[str]] = mapped_column(String(64), nullable=True, index=True)
    auto_diagnostic_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    poisoning_flags_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    reviewer_id: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    reviewer_notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    reviewed_at: Mapped[Optional[datetime.datetime]] = mapped_column(DateTime, nullable=True)
    model_version: Mapped[str] = mapped_column(String(128), nullable=False, default="gemini-3.5-flash-lite")
    rag_config_version: Mapped[str] = mapped_column(String(128), nullable=False, default="v2_combined_config_A_1932")
    tcn_checkpoint_version: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    created_at: Mapped[datetime.datetime] = mapped_column(DateTime, default=_utcnow, nullable=False, index=True)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "conversation_id": self.conversation_id,
            "message_id": self.message_id,
            "owner_id": self.owner_id,
            "original_query": self.original_query,
            "retrieved_chunk_ids": _safe_json_loads(self.retrieved_chunk_ids_json, []),
            "faiss_rankings": _safe_json_loads(self.faiss_rankings_json, {}),
            "bm25_rankings": _safe_json_loads(self.bm25_rankings_json, {}),
            "rrf_scores": _safe_json_loads(self.rrf_scores_json, {}),
            "cross_encoder_scores": _safe_json_loads(self.cross_encoder_scores_json, {}),
            "final_context_chunks": _safe_json_loads(self.final_context_chunks_json, []),
            "generated_answer": self.generated_answer,
            "source_citations": _safe_json_loads(self.source_citations_json, []),
            "rating": self.rating,
            "category": self.category,
            "user_correction": self.user_correction,
            "supporting_evidence": self.supporting_evidence,
            "verification_status": self.verification_status,
            "failure_classification": self.failure_classification,
            "auto_diagnostic": _safe_json_loads(self.auto_diagnostic_json, {}),
            "poisoning_flags": _safe_json_loads(self.poisoning_flags_json, []),
            "reviewer_id": self.reviewer_id,
            "reviewer_notes": self.reviewer_notes,
            "reviewed_at": self.reviewed_at.isoformat() + "Z" if self.reviewed_at else None,
            "model_version": self.model_version,
            "rag_config_version": self.rag_config_version,
            "tcn_checkpoint_version": self.tcn_checkpoint_version,
            "created_at": self.created_at.isoformat() + "Z",
        }


class VerifiedCorrection(Base):
    """
    Separate verified knowledge collection for mentor/admin-approved corrections.
    Unverified feedback NEVER enters this table.
    """
    __tablename__ = "verified_corrections"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_new_uuid)
    feedback_id: Mapped[Optional[str]] = mapped_column(
        String(64), ForeignKey("feedback_records.id", ondelete="SET NULL"), nullable=True, index=True
    )
    original_question: Mapped[str] = mapped_column(Text, nullable=False)
    corrected_answer: Mapped[str] = mapped_column(Text, nullable=False)
    supporting_chunk_ids_json: Mapped[str] = mapped_column(Text, nullable=False)
    supporting_passages_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    source_metadata_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    verification_status: Mapped[str] = mapped_column(String(32), nullable=False, default="approved", index=True)
    reviewer_id: Mapped[str] = mapped_column(String(128), nullable=False)
    reviewer_notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True, index=True)
    created_at: Mapped[datetime.datetime] = mapped_column(DateTime, default=_utcnow, nullable=False)
    updated_at: Mapped[datetime.datetime] = mapped_column(DateTime, default=_utcnow, onupdate=_utcnow, nullable=False)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "feedback_id": self.feedback_id,
            "original_question": self.original_question,
            "corrected_answer": self.corrected_answer,
            "supporting_chunk_ids": _safe_json_loads(self.supporting_chunk_ids_json, []),
            "supporting_passages": _safe_json_loads(self.supporting_passages_json, []),
            "source_metadata": _safe_json_loads(self.source_metadata_json, []),
            "verification_status": self.verification_status,
            "reviewer_id": self.reviewer_id,
            "reviewer_notes": self.reviewer_notes,
            "version": self.version,
            "is_active": bool(self.is_active),
            "created_at": self.created_at.isoformat() + "Z",
            "updated_at": self.updated_at.isoformat() + "Z",
        }


class ModelVersionRecord(Base):
    """Version registry supporting baseline preservation, gated promotion, and rollback."""
    __tablename__ = "model_versions"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_new_uuid)
    component: Mapped[str] = mapped_column(String(64), nullable=False, index=True)  # rag_config | reranker | adaptive_ranking | tcn_checkpoint
    version_tag: Mapped[str] = mapped_column(String(128), nullable=False, unique=True)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    config_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    is_baseline: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, index=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="candidate")  # baseline | candidate | promoted | rolled_back
    promoted_by: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    promoted_at: Mapped[Optional[datetime.datetime]] = mapped_column(DateTime, nullable=True)
    created_at: Mapped[datetime.datetime] = mapped_column(DateTime, default=_utcnow, nullable=False)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "component": self.component,
            "version_tag": self.version_tag,
            "description": self.description,
            "config": _safe_json_loads(self.config_json, {}),
            "is_baseline": bool(self.is_baseline),
            "is_active": bool(self.is_active),
            "status": self.status,
            "promoted_by": self.promoted_by,
            "promoted_at": self.promoted_at.isoformat() + "Z" if self.promoted_at else None,
            "created_at": self.created_at.isoformat() + "Z",
        }


class EvaluationHistoryRecord(Base):
    """Independent evaluation records required before any candidate model promotion."""
    __tablename__ = "evaluation_history"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_new_uuid)
    version_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("model_versions.id", ondelete="CASCADE"), nullable=False, index=True
    )
    component: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    dataset_name: Mapped[str] = mapped_column(String(160), nullable=False)
    metrics_json: Mapped[str] = mapped_column(Text, nullable=False)
    baseline_comparison_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    passed_gate: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    evaluator_id: Mapped[str] = mapped_column(String(128), nullable=False)
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    evaluated_at: Mapped[datetime.datetime] = mapped_column(DateTime, default=_utcnow, nullable=False)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "version_id": self.version_id,
            "component": self.component,
            "dataset_name": self.dataset_name,
            "metrics": _safe_json_loads(self.metrics_json, {}),
            "baseline_comparison": _safe_json_loads(self.baseline_comparison_json, {}),
            "passed_gate": bool(self.passed_gate),
            "evaluator_id": self.evaluator_id,
            "notes": self.notes,
            "evaluated_at": self.evaluated_at.isoformat() + "Z",
        }
