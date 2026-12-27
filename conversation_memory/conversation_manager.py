#!/opt/anaconda3/bin/python3
"""
conversation_manager.py — Persistent Conversation CRUD, Grouping, Export & Isolation
====================================================================================
Handles all persistent conversation lifecycle operations backed by SQLite + SQLAlchemy:
  - Create, list (grouped by Today / Yesterday / Previous 7 Days / Older), search,
    rename, delete (with private attachment/index cleanup), clear all, and export
    (JSON / Markdown).
  - Strict `owner_id` authorization checks on every conversation, message, engine
    context, prediction, and attachment.
  - Automatic concise title generation from the first meaningful user message.
  - Persistent saving & restoration of structured TCN EngineContext + TCNPrediction
    records (never reconstructing numerical values via LLM!).
  - Secret / API-key redaction guard before persisting any message or metadata.
"""

import datetime
import json
import re
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy import desc, or_, select

from attachment_manager import AttachmentManager
from conversation_models import (
    Attachment,
    Conversation,
    ConversationSummary,
    EngineContext,
    Message,
    SourceCitation,
    TCNPrediction,
    _utcnow,
)
from database import DatabaseManager

# Patterns scrubbed before any text is written to SQLite (Task 9 — never store API keys)
_SECRET_PATTERNS = [
    re.compile(r"AIza[0-9A-Za-z_\-]{20,}"),
    re.compile(r"sk-[0-9A-Za-z_\-]{20,}"),
    re.compile(r"(?i)(GEMINI_API_KEY|API_KEY|Bearer)\s*[:=]\s*['\"]?[A-Za-z0-9_\-\.]{16,}['\"]?"),
]


def redact_secrets(text: str) -> str:
    out = str(text or "")
    for pat in _SECRET_PATTERNS:
        out = pat.sub("[REDACTED_SECRET]", out)
    return out


def estimate_tokens(text: str) -> int:
    return max(1, len(str(text or "")) // 4)


def generate_conversation_title(first_message: str, max_len: int = 48) -> str:
    """
    Generate a clean, concise ChatGPT-style conversation title from the first
    meaningful user message without extra LLM round-trip latency.
    """
    clean = re.sub(r"\s+", " ", (first_message or "").strip())
    clean = re.sub(r"^[\[\(][^\]\)]+[\]\)]\s*", "", clean)
    if not clean:
        return "New chat"

    # Special pattern for engine RUL requests -> crisp title like "Engine 58 RUL analysis"
    m_eng = re.search(r"\bengine\s*#?\s*(\d+)\b", clean, flags=re.IGNORECASE)
    if m_eng and re.search(r"\b(rul|diagnos|predict|remaining|health|analy)", clean, flags=re.IGNORECASE):
        return f"Engine {m_eng.group(1)} RUL analysis"

    # Strip common leading question boilerplate for tighter titles
    stripped = re.sub(
        r"^(please\s+|can you\s+|could you\s+|tell me\s+|explain\s+|what is\s+|what are\s+|how does\s+|how do\s+|why does\s+)",
        "",
        clean,
        flags=re.IGNORECASE,
    ).strip(" ?!.,;:")
    if len(stripped) < 6:
        stripped = clean.strip(" ?!.,;:")

    title = stripped[0].upper() + stripped[1:] if stripped else "New chat"
    if len(title) > max_len:
        cut = title[:max_len].rsplit(" ", 1)[0].strip(" ,;:-")
        title = (cut or title[:max_len]) + "…"
    return title


def _time_bucket(dt_utc: datetime.datetime, now_utc: datetime.datetime) -> str:
    today = now_utc.date()
    d = dt_utc.date()
    delta_days = (today - d).days
    if delta_days <= 0:
        return "Today"
    if delta_days == 1:
        return "Yesterday"
    if delta_days <= 7:
        return "Previous 7 Days"
    return "Older"


class ConversationManager:
    """Thread-safe SQLAlchemy service managing persistent conversations & contexts."""

    def __init__(self, db: DatabaseManager, attachments: Optional[AttachmentManager] = None):
        self.db = db
        self.attachments = attachments or AttachmentManager(db)

    def create_conversation(
        self,
        owner_id: str = "local_default",
        title: Optional[str] = None,
    ) -> Dict[str, Any]:
        clean_title = redact_secrets(title).strip()[:180] if title else "New chat"
        with self.db.session_scope() as session:
            conv = Conversation(
                owner_id=owner_id,
                title=clean_title or "New chat",
                title_is_custom=bool(title),
            )
            session.add(conv)
            session.flush()
            return conv.to_dict()

    def ensure_conversation(
        self,
        conversation_id: Optional[str],
        owner_id: str = "local_default",
    ) -> Dict[str, Any]:
        """Return existing conversation if owned by `owner_id`, otherwise create a new one."""
        if conversation_id:
            with self.db.session_scope() as session:
                conv = session.get(Conversation, conversation_id)
                if conv is not None:
                    if conv.owner_id != owner_id:
                        raise PermissionError("Unauthorized access to conversation.")
                    return conv.to_dict()
        return self.create_conversation(owner_id=owner_id)

    def list_conversations(
        self,
        owner_id: str = "local_default",
        search_query: Optional[str] = None,
        limit: int = 200,
    ) -> Dict[str, Any]:
        """
        Return conversations ordered by most recent activity (`updated_at DESC`),
        optionally filtered by search query across title, messages, and engine labels,
        grouped into Today / Yesterday / Previous 7 Days / Older.
        """
        q = (search_query or "").strip()
        with self.db.session_scope() as session:
            stmt = select(Conversation).where(
                Conversation.owner_id == owner_id,
                Conversation.is_archived == False,  # noqa: E712
            )
            if q:
                like = f"%{q}%"
                msg_sub = select(Message.conversation_id).where(Message.content.ilike(like))
                eng_sub = select(EngineContext.conversation_id).where(EngineContext.engine_label.ilike(like))
                stmt = stmt.where(
                    or_(
                        Conversation.title.ilike(like),
                        Conversation.id.in_(msg_sub),
                        Conversation.id.in_(eng_sub),
                    )
                )
            stmt = stmt.order_by(desc(Conversation.updated_at)).limit(limit)
            convs = list(session.scalars(stmt).all())

            now_utc = _utcnow()
            groups: Dict[str, List[Dict[str, Any]]] = {
                "Today": [],
                "Yesterday": [],
                "Previous 7 Days": [],
                "Older": [],
            }
            flat: List[Dict[str, Any]] = []
            for c in convs:
                d = c.to_dict()
                d["bucket"] = _time_bucket(c.updated_at, now_utc)
                flat.append(d)
                groups[d["bucket"]].append(d)

        return {
            "total": len(flat),
            "conversations": flat,
            "groups": groups,
        }

    def rename_conversation(
        self,
        conversation_id: str,
        owner_id: str,
        new_title: str,
    ) -> Dict[str, Any]:
        clean = redact_secrets(new_title).strip()[:180]
        if not clean:
            raise ValueError("Conversation title cannot be empty.")
        with self.db.session_scope() as session:
            conv = session.get(Conversation, conversation_id)
            if conv is None or conv.owner_id != owner_id:
                raise PermissionError("Conversation not found or access denied.")
            conv.title = clean
            conv.title_is_custom = True
            conv.updated_at = _utcnow()
            session.flush()
            return conv.to_dict()

    def delete_conversation(
        self,
        conversation_id: str,
        owner_id: str,
    ) -> bool:
        """Delete conversation, cascade all DB child records, and wipe private disk files/indexes."""
        att_paths: List[Tuple[Optional[str], Optional[str]]] = []
        with self.db.session_scope() as session:
            conv = session.get(Conversation, conversation_id)
            if conv is None or conv.owner_id != owner_id:
                return False
            for att in conv.attachments:
                att_paths.append((att.storage_path, att.index_dir))
            session.delete(conv)

        self.attachments.cleanup_conversation_files(conversation_id, att_paths)
        return True

    def clear_all_conversations(self, owner_id: str = "local_default") -> int:
        """Delete all conversations and private files belonging strictly to `owner_id`."""
        to_cleanup: List[Tuple[str, List[Tuple[Optional[str], Optional[str]]]]] = []
        with self.db.session_scope() as session:
            convs = list(
                session.scalars(select(Conversation).where(Conversation.owner_id == owner_id)).all()
            )
            for conv in convs:
                paths = [(a.storage_path, a.index_dir) for a in conv.attachments]
                to_cleanup.append((conv.id, paths))
                session.delete(conv)

        for cid, paths in to_cleanup:
            self.attachments.cleanup_conversation_files(cid, paths)
        return len(to_cleanup)

    def add_message(
        self,
        conversation_id: str,
        owner_id: str,
        role: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
        citations: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Persist a message (+ optional source citations), redact secrets, and auto-title on first user turn."""
        safe_content = redact_secrets(content)
        safe_meta_str = redact_secrets(json.dumps(metadata or {}))
        toks = estimate_tokens(safe_content)

        with self.db.session_scope() as session:
            conv = session.get(Conversation, conversation_id)
            if conv is None or conv.owner_id != owner_id:
                raise PermissionError("Conversation not found or access denied.")

            # Auto-title from first meaningful user message if not custom-renamed
            if role == "user" and not conv.title_is_custom and conv.title == "New chat":
                conv.title = generate_conversation_title(safe_content)

            msg = Message(
                conversation_id=conversation_id,
                role=role,
                content=safe_content,
                token_estimate=toks,
                metadata_json=safe_meta_str,
            )
            session.add(msg)
            session.flush()

            if citations:
                for idx, c in enumerate(citations, 1):
                    sc = SourceCitation(
                        conversation_id=conversation_id,
                        message_id=msg.id,
                        evidence_id=str(c.get("evidence_id") or f"E{c.get('rank') or idx}"),
                        chunk_id=str(c.get("chunk_id") or ""),
                        source=str(c.get("source") or ""),
                        chapter=str(c.get("chapter") or "") or None,
                        section=str(c.get("section") or "") or None,
                        subsection=str(c.get("subsection") or "") or None,
                        page_citation=str(c.get("page_citation") or "") or None,
                        rerank_score=(
                            float(c["rerank_score"])
                            if c.get("rerank_score") is not None
                            else (
                                float(c["scores"]["rerank_score"])
                                if isinstance(c.get("scores"), dict) and c["scores"].get("rerank_score") is not None
                                else None
                            )
                        ),
                        cited_in_answer=bool(c.get("cited_in_answer", False)),
                        excerpt=redact_secrets(str(c.get("text") or c.get("excerpt") or ""))[:1500],
                    )
                    session.add(sc)

            conv.updated_at = _utcnow()
            session.flush()
            return msg.to_dict(include_citations=True)

    def save_engine_context_and_prediction(
        self,
        conversation_id: str,
        owner_id: str,
        engine_id: int,
        source_kind: str,
        dataset_or_checkpoint: str,
        model_version: str,
        selected_cycle: Optional[int],
        cycles_supplied: int,
        success: bool,
        pred_rul_cycles: Optional[float],
        pred_rul_capped: Optional[float],
        rul_unit: str = "operating cycles",
        uncertainty_calibrated: bool = False,
        mc_std: Optional[float] = None,
        conformal_90_low: Optional[float] = None,
        conformal_90_high: Optional[float] = None,
        conformal_95_low: Optional[float] = None,
        conformal_95_high: Optional[float] = None,
        risk_level: Optional[str] = None,
        degradation_slope: Optional[float] = None,
        member_predictions: Optional[Dict[str, Any]] = None,
        rul_trajectory: Optional[List[Dict[str, Any]]] = None,
        rul_changes: Optional[List[Dict[str, Any]]] = None,
        sensor_histories: Optional[Dict[str, Any]] = None,
        credentials: Optional[Dict[str, Any]] = None,
        validation: Optional[Dict[str, Any]] = None,
        distribution: Optional[Dict[str, Any]] = None,
        sensor_trends: Optional[List[Dict[str, Any]]] = None,
        limitations: Optional[List[str]] = None,
        attachment_id: Optional[str] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        Persist structured EngineContext + TCNPrediction strictly scoped to
        `conversation_id`, marking it active for this conversation only.
        """
        creds = credentials or {}
        model_tag = f" ({creds['engine_model']})" if creds.get("engine_model") else ""
        label = f"Engine #{engine_id}{model_tag} [{dataset_or_checkpoint}]"

        with self.db.session_scope() as session:
            conv = session.get(Conversation, conversation_id)
            if conv is None or conv.owner_id != owner_id:
                raise PermissionError("Conversation not found or access denied.")

            # Deactivate previous engine contexts inside THIS conversation only
            for prev in conv.engine_contexts:
                prev.is_active = False

            ctx = EngineContext(
                conversation_id=conversation_id,
                attachment_id=attachment_id,
                engine_id=int(engine_id),
                engine_label=label,
                source_kind=source_kind,
                dataset_or_checkpoint=dataset_or_checkpoint,
                model_version=model_version,
                selected_cycle=int(selected_cycle) if selected_cycle is not None else None,
                cycles_supplied=int(cycles_supplied or 0),
                credentials_json=redact_secrets(json.dumps(creds)),
                validation_json=json.dumps(validation or {}),
                distribution_json=json.dumps(distribution or {}),
                sensor_trends_json=json.dumps(sensor_trends or []),
                limitations_json=json.dumps(limitations or []),
                is_active=True,
            )
            session.add(ctx)
            session.flush()

            pred = TCNPrediction(
                conversation_id=conversation_id,
                engine_context_id=ctx.id,
                engine_id=int(engine_id),
                checkpoint_id=dataset_or_checkpoint,
                model_version=model_version,
                selected_cycle=int(selected_cycle) if selected_cycle is not None else None,
                cycles_supplied=int(cycles_supplied or 0),
                success=bool(success),
                pred_rul_cycles=float(pred_rul_cycles) if pred_rul_cycles is not None else None,
                pred_rul_capped=float(pred_rul_capped) if pred_rul_capped is not None else None,
                rul_unit=rul_unit,
                uncertainty_calibrated=bool(uncertainty_calibrated),
                mc_std=float(mc_std) if mc_std is not None else None,
                conformal_90_low=float(conformal_90_low) if conformal_90_low is not None else None,
                conformal_90_high=float(conformal_90_high) if conformal_90_high is not None else None,
                conformal_95_low=float(conformal_95_low) if conformal_95_low is not None else None,
                conformal_95_high=float(conformal_95_high) if conformal_95_high is not None else None,
                risk_level=risk_level,
                degradation_slope=float(degradation_slope) if degradation_slope is not None else None,
                member_predictions_json=json.dumps(member_predictions or {}),
                rul_trajectory_json=json.dumps(rul_trajectory or []),
                rul_changes_json=json.dumps(rul_changes or []),
                sensor_histories_json=json.dumps(sensor_histories or {}),
            )
            session.add(pred)
            conv.active_engine_context_id = ctx.id
            conv.updated_at = _utcnow()
            session.flush()
            return ctx.to_dict(), pred.to_dict(include_series=True)

    def clear_active_engine_context(self, conversation_id: str, owner_id: str) -> None:
        with self.db.session_scope() as session:
            conv = session.get(Conversation, conversation_id)
            if conv is None or conv.owner_id != owner_id:
                raise PermissionError("Conversation not found or access denied.")
            conv.active_engine_context_id = None
            for ctx in conv.engine_contexts:
                ctx.is_active = False

    def get_conversation_detail(
        self,
        conversation_id: str,
        owner_id: str = "local_default",
    ) -> Dict[str, Any]:
        """Restore complete conversation state: messages, citations, saved engine context, predictions, attachments, summary."""
        with self.db.session_scope() as session:
            conv = session.get(Conversation, conversation_id)
            if conv is None or conv.owner_id != owner_id:
                raise PermissionError("Conversation not found or access denied.")

            messages = [m.to_dict(include_citations=True) for m in conv.messages]
            attachments = [a.to_dict() for a in conv.attachments]
            contexts = [ec.to_dict() for ec in conv.engine_contexts]
            predictions = [p.to_dict(include_series=False) for p in conv.predictions]

            active_ctx = None
            active_pred = None
            if conv.active_engine_context_id:
                ec_obj = session.get(EngineContext, conv.active_engine_context_id)
                if ec_obj and ec_obj.conversation_id == conversation_id:
                    active_ctx = ec_obj.to_dict()
                    if ec_obj.predictions:
                        active_pred = ec_obj.predictions[-1].to_dict(include_series=True)

            latest_summary = conv.summaries[-1].to_dict() if conv.summaries else None

            return {
                "conversation": conv.to_dict(),
                "messages": messages,
                "attachments": attachments,
                "engine_contexts": contexts,
                "predictions": predictions,
                "active_engine_context": active_ctx,
                "active_prediction": active_pred,
                "latest_summary": latest_summary,
            }

    def export_conversation(
        self,
        conversation_id: str,
        owner_id: str = "local_default",
        fmt: str = "json",
    ) -> Tuple[str, str, str]:
        """
        Export a conversation as JSON or Markdown.
        Returns `(content_str, mimetype, filename)`.
        """
        detail = self.get_conversation_detail(conversation_id, owner_id=owner_id)
        safe_slug = re.sub(r"[^a-zA-Z0-9_\-]+", "_", detail["conversation"]["title"]).strip("_")[:48] or "conversation"

        if fmt.lower() in ("md", "markdown"):
            conv = detail["conversation"]
            lines = [
                f"# {conv['title']}",
                "",
                f"- **Conversation ID:** `{conv['id']}`",
                f"- **Created:** {conv['created_at']}",
                f"- **Last Updated:** {conv['updated_at']}",
                "- **Disclaimer:** Research prototype output (TCN + Grounded RAG) — NOT for aircraft airworthiness or return-to-service decisions.",
                "",
            ]
            if detail["predictions"]:
                lines.append("## Recorded TCN Predictions")
                for p in detail["predictions"]:
                    rul_str = f"{p['pred_rul_cycles']} {p['rul_unit']}" if p["success"] else "Withheld"
                    ci_str = (
                        f" (95% CI: [{p['conformal_95_low']}, {p['conformal_95_high']}])"
                        if p.get("uncertainty_calibrated") and p.get("conformal_95_low") is not None
                        else " (uncalibrated)"
                    )
                    lines.append(
                        f"- **Engine #{p['engine_id']}** (Cycle {p['selected_cycle']}, Checkpoint `{p['checkpoint_id']}`, "
                        f"Recorded `{p['predicted_at']}`): **{rul_str}**{ci_str}"
                    )
                lines.append("")
            if detail["attachments"]:
                lines.append("## Attachments")
                for a in detail["attachments"]:
                    lines.append(
                        f"- `{a['original_filename']}` ({a['file_type'].upper()}, status={a['processing_status']}, sha256=`{a['file_hash'][:12]}…`)"
                    )
                lines.append("")

            lines.append("## Conversation Transcript")
            lines.append("")
            for m in detail["messages"]:
                who = "User" if m["role"] == "user" else "Aero Engine AI"
                lines.append(f"### {who} ({m['created_at']})")
                lines.append("")
                lines.append(m["content"])
                lines.append("")
                if m.get("citations"):
                    cited = [c for c in m["citations"] if c.get("cited_in_answer")] or m["citations"][:5]
                    lines.append("**Sources:**")
                    for c in cited:
                        lines.append(
                            f"- `{c['chunk_id']}` | {c['source']} | {c.get('section') or ''} | {c.get('page_citation') or ''}"
                        )
                    lines.append("")
            return "\n".join(lines), "text/markdown; charset=utf-8", f"{safe_slug}.md"

        return json.dumps(detail, indent=2), "application/json; charset=utf-8", f"{safe_slug}.json"
