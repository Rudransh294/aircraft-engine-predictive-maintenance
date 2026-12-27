#!/opt/anaconda3/bin/python3
"""
conversation_summary.py — Token-Budget Rolling Conversation Summarizer
======================================================================
Summarizes older turns in long conversations while strictly preserving exact
numerical TCN predictions, engine IDs, cycles, checkpoints, attachments, and
source citations in structured `key_facts_json` (never trusting an LLM alone
to remember exact numerical RUL values!).
"""

import json
from typing import Any, Dict, List, Optional

from sqlalchemy import select

from conversation_models import (
    Attachment,
    ConversationSummary,
    EngineContext,
    Message,
    SourceCitation,
    TCNPrediction,
)
from database import DatabaseManager

# Summarization policy defaults (configurable for testing)
DEFAULT_KEEP_RECENT_MESSAGES = 6
DEFAULT_TRIGGER_MESSAGES = 8
DEFAULT_TRIGGER_TOKENS = 1800


def extract_structured_key_facts(session, conversation_id: str) -> Dict[str, Any]:
    """
    Deterministically pull exact numerical values, engine IDs, prediction cycles,
    checkpoints, attachments, and cited chunk IDs directly from SQLite tables.
    """
    preds = list(
        session.scalars(
            select(TCNPrediction)
            .where(TCNPrediction.conversation_id == conversation_id)
            .order_by(TCNPrediction.predicted_at)
        ).all()
    )
    atts = list(
        session.scalars(
            select(Attachment).where(Attachment.conversation_id == conversation_id)
        ).all()
    )
    cites = list(
        session.scalars(
            select(SourceCitation).where(
                SourceCitation.conversation_id == conversation_id,
                SourceCitation.cited_in_answer == True,  # noqa: E712
            )
        ).all()
    )

    pred_facts = []
    for p in preds:
        pred_facts.append({
            "prediction_id": p.id,
            "engine_id": p.engine_id,
            "selected_cycle": p.selected_cycle,
            "checkpoint_id": p.checkpoint_id,
            "success": bool(p.success),
            "pred_rul_cycles": p.pred_rul_cycles,
            "conformal_95_low": p.conformal_95_low,
            "conformal_95_high": p.conformal_95_high,
            "risk_level": p.risk_level,
            "predicted_at": p.predicted_at.isoformat() + "Z",
        })

    att_facts = [
        {"filename": a.original_filename, "file_type": a.file_type, "status": a.processing_status}
        for a in atts
    ]
    cited_chunks = sorted(set(c.chunk_id for c in cites if c.chunk_id))[:25]

    return {
        "recorded_predictions": pred_facts,
        "attachments": att_facts,
        "cited_chunk_ids": cited_chunks,
    }


def _deterministic_extractive_summary(
    prior_summary: Optional[str],
    older_messages: List[Message],
    key_facts: Dict[str, Any],
) -> str:
    """Fast, zero-hallucination fallback summary preserving topics and exact facts."""
    bullets: List[str] = []
    if prior_summary:
        bullets.append(prior_summary.strip()[:500])

    for m in older_messages:
        snippet = " ".join(m.content.split())[:170]
        tag = "User asked" if m.role == "user" else "Assistant noted"
        bullets.append(f"- {tag}: {snippet}")

    # Trim bullets cleanly to stay well within summary token budget (~300 tokens)
    joined = "\n".join(bullets[-10:])
    if key_facts.get("recorded_predictions"):
        p_strs = [
            f"Engine #{p['engine_id']} (cycle {p['selected_cycle']}): "
            f"{p['pred_rul_cycles']} cycles [{p['checkpoint_id']}]"
            if p["success"]
            else f"Engine #{p['engine_id']}: prediction withheld"
            for p in key_facts["recorded_predictions"][-5:]
        ]
        joined += "\nStructured Recorded Predictions: " + "; ".join(p_strs)
    return joined[:1600]


def maybe_summarize_conversation(
    db: DatabaseManager,
    conversation_id: str,
    gemini_client: Any = None,
    gemini_model: str = "gemini-3.5-flash-lite",
    keep_recent: int = DEFAULT_KEEP_RECENT_MESSAGES,
    trigger_messages: int = DEFAULT_TRIGGER_MESSAGES,
    trigger_tokens: int = DEFAULT_TRIGGER_TOKENS,
    use_llm: bool = True,
) -> Optional[Dict[str, Any]]:
    """
    Create or update a rolling `ConversationSummary` covering older turns outside
    the recent sliding window when message count or token budget exceeds threshold.
    Returns the newly saved summary dict, or `None` if no summarization was needed.
    """
    with db.session_scope() as session:
        msgs = list(
            session.scalars(
                select(Message)
                .where(Message.conversation_id == conversation_id)
                .order_by(Message.id)
            ).all()
        )
        if len(msgs) < trigger_messages:
            total_toks = sum(m.token_estimate for m in msgs)
            if total_toks < trigger_tokens or len(msgs) <= keep_recent:
                return None

        cutoff_idx = max(0, len(msgs) - keep_recent)
        if cutoff_idx <= 0:
            return None

        older_all = msgs[:cutoff_idx]
        target_msg_id = older_all[-1].id

        prev_summary = session.scalars(
            select(ConversationSummary)
            .where(ConversationSummary.conversation_id == conversation_id)
            .order_by(ConversationSummary.id.desc())
            .limit(1)
        ).first()

        if prev_summary is not None and prev_summary.covered_up_to_message_id >= target_msg_id:
            return None  # Already up to date

        prev_covered = prev_summary.covered_up_to_message_id if prev_summary else 0
        new_older = [m for m in older_all if m.id > prev_covered]
        if not new_older:
            return None

        key_facts = extract_structured_key_facts(session, conversation_id)
        prior_text = prev_summary.summary_text if prev_summary else None

        summary_text: Optional[str] = None
        if use_llm and gemini_client is not None:
            try:
                from google.genai import types
                import sys as _sys
                _rag_d = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "rag_improved"))
                if _rag_d not in _sys.path:
                    _sys.path.insert(0, _rag_d)
                from gemini_client import generate_content_with_retry
                transcript = "\n".join(
                    f"{m.role.upper()}: {' '.join(m.content.split())[:400]}"
                    for m in new_older
                )
                prompt = (
                    "Summarize the older turns of this aero-engine predictive maintenance conversation "
                    "into 4-6 concise bullet points (<= 180 words). Preserve all engine IDs, sensor names, "
                    "operating cycles, and maintenance topics discussed. Do NOT invent new numbers.\n\n"
                    f"{('PRIOR SUMMARY:\n' + prior_text + '\n\n') if prior_text else ''}"
                    f"NEW OLDER TURNS:\n{transcript}"
                )
                res_s = generate_content_with_retry(
                    client=gemini_client,
                    model=gemini_model,
                    contents=prompt,
                    config=types.GenerateContentConfig(temperature=0.0, max_output_tokens=320),
                    max_attempts=2,
                )
                cand = (res_s.text or "").strip()
                if cand:
                    summary_text = cand[:1800]
            except Exception:
                summary_text = None

        if not summary_text:
            summary_text = _deterministic_extractive_summary(prior_text, new_older, key_facts)

        row = ConversationSummary(
            conversation_id=conversation_id,
            summary_text=summary_text,
            covered_up_to_message_id=target_msg_id,
            messages_covered=len(older_all),
            key_facts_json=json.dumps(key_facts),
        )
        session.add(row)
        session.flush()
        return row.to_dict()
