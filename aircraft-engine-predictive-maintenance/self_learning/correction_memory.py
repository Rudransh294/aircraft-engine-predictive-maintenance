#!/opt/anaconda3/bin/python3
"""
correction_memory.py — Separate Verified Correction Memory (BGE + FAISS)
========================================================================
Maintains a dedicated searchable vector collection for mentor/admin-APPROVED
corrections stored under `self_learning/private_storage/correction_memory/`.

Strict separation & safety rules:
  1. Preserves the original FAA + PDM combined knowledge base (1,932 chunks)
     completely untouched — verified corrections live in a separate SQLite table
     (`verified_corrections`) and separate FAISS index.
  2. ONLY entries with `verification_status == "approved"` AND `is_active == True`
     are indexed and searchable. Unverified/pending/rejected feedback NEVER enters
     this collection or Gemini's prompt.
  3. Uses the existing shared `BAAI/bge-base-en-v1.5` embedding model (zero extra RAM).
  4. Retrieves approved corrections ONLY when semantic cosine similarity exceeds
     `min_similarity` (default `0.72`) so unrelated queries remain completely unaffected.
"""

import json
import os
import sys
from typing import Any, Dict, List, Optional

import faiss
import numpy as np
from sqlalchemy import desc, select

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJ = os.path.abspath(os.path.join(_HERE, ".."))
_MEM_DIR = os.path.join(_PROJ, "conversation_memory")
for _p in (_HERE, _MEM_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from conversation_models import VerifiedCorrection, _utcnow
from database import DatabaseManager

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
DEFAULT_CORRECTION_INDEX_DIR = os.path.join(_HERE, "private_storage", "correction_memory")


class VerifiedCorrectionMemory:
    """Separate BGE-embedded FAISS collection for approved technical corrections."""

    def __init__(
        self,
        db: DatabaseManager,
        index_dir: Optional[str] = None,
        embed_model: Any = None,
    ):
        self.db = db
        self.index_dir = os.path.abspath(index_dir or DEFAULT_CORRECTION_INDEX_DIR)
        os.makedirs(self.index_dir, exist_ok=True)
        self.embed_model = embed_model
        self._meta_path = os.path.join(self.index_dir, "corrections.json")
        self._emb_path = os.path.join(self.index_dir, "embeddings.npy")
        self._faiss_path = os.path.join(self.index_dir, "index.faiss")

    def add_verified_correction(
        self,
        original_question: str,
        corrected_answer: str,
        supporting_chunk_ids: List[str],
        supporting_passages: List[Dict[str, Any]],
        source_metadata: List[Dict[str, Any]],
        reviewer_id: str,
        feedback_id: Optional[str] = None,
        reviewer_notes: Optional[str] = None,
        embed_model: Any = None,
    ) -> Dict[str, Any]:
        """
        Store an approved correction in `verified_corrections` and rebuild the
        private BGE FAISS index immediately.
        """
        if not reviewer_id or not reviewer_id.strip():
            raise ValueError("reviewer_id is required to create a verified correction.")
        if not original_question.strip() or not corrected_answer.strip():
            raise ValueError("Both original_question and corrected_answer are required.")
        if not supporting_chunk_ids and not source_metadata:
            raise ValueError(
                "Unsupported correction blocked: at least one verified FAA/PDM chunk ID "
                "or approved source reference is required."
            )

        with self.db.session_scope() as session:
            # Check if a prior version exists for the same feedback_id
            next_ver = 1
            if feedback_id:
                prev = list(
                    session.scalars(
                        select(VerifiedCorrection).where(VerifiedCorrection.feedback_id == feedback_id)
                    ).all()
                )
                for p in prev:
                    p.is_active = False
                    next_ver = max(next_ver, p.version + 1)

            row = VerifiedCorrection(
                feedback_id=feedback_id,
                original_question=original_question.strip(),
                corrected_answer=corrected_answer.strip(),
                supporting_chunk_ids_json=json.dumps(list(supporting_chunk_ids)),
                supporting_passages_json=json.dumps(list(supporting_passages)),
                source_metadata_json=json.dumps(list(source_metadata)),
                verification_status="approved",
                reviewer_id=reviewer_id.strip(),
                reviewer_notes=(reviewer_notes or "").strip() or None,
                version=next_ver,
                is_active=True,
            )
            session.add(row)
            session.flush()
            out = row.to_dict()

        self.rebuild_index(embed_model=embed_model or self.embed_model)
        return out

    def revoke_correction(
        self,
        correction_id: str,
        reviewer_id: str,
        reason: Optional[str] = None,
        embed_model: Any = None,
    ) -> Optional[Dict[str, Any]]:
        """Deactivate/revoke a verified correction and immediately remove it from FAISS."""
        with self.db.session_scope() as session:
            row = session.get(VerifiedCorrection, correction_id)
            if row is None:
                return None
            row.verification_status = "revoked"
            row.is_active = False
            row.reviewer_notes = f"[REVOKED by {reviewer_id}] {reason or ''}".strip()
            row.updated_at = _utcnow()
            session.flush()
            out = row.to_dict()

        self.rebuild_index(embed_model=embed_model or self.embed_model)
        return out

    def list_corrections(self, active_only: bool = False) -> List[Dict[str, Any]]:
        with self.db.session_scope() as session:
            stmt = select(VerifiedCorrection)
            if active_only:
                stmt = stmt.where(
                    VerifiedCorrection.verification_status == "approved",
                    VerifiedCorrection.is_active == True,  # noqa: E712
                )
            stmt = stmt.order_by(desc(VerifiedCorrection.updated_at))
            return [r.to_dict() for r in session.scalars(stmt).all()]

    def rebuild_index(self, embed_model: Any = None) -> int:
        """Rebuild the private BGE+FAISS index strictly from approved & active corrections."""
        em = embed_model or self.embed_model
        active = self.list_corrections(active_only=True)

        with open(self._meta_path, "w", encoding="utf-8") as f:
            json.dump(active, f, indent=2)

        if not active:
            for p in (self._emb_path, self._faiss_path):
                if os.path.exists(p):
                    os.remove(p)
            return 0

        if em is not None:
            texts = [
                f"Question: {c['original_question']}\nVerified Answer: {c['corrected_answer'][:500]}"
                for c in active
            ]
            embs = em.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            ).astype(np.float32)
            np.save(self._emb_path, embs)
            idx = faiss.IndexFlatIP(embs.shape[1])
            idx.add(embs)
            faiss.write_index(idx, self._faiss_path)

        return len(active)

    def search_verified_corrections(
        self,
        query: str,
        embed_model: Any = None,
        top_k: int = 2,
        min_similarity: float = 0.72,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve approved, active corrections relevant to `query` using BGE cosine
        similarity. Returns ONLY matches with `similarity >= min_similarity`.
        """
        em = embed_model or self.embed_model
        if not query or not query.strip():
            return []

        if not os.path.exists(self._meta_path):
            self.rebuild_index(embed_model=em)
        if not os.path.exists(self._meta_path):
            return []

        with open(self._meta_path, "r", encoding="utf-8") as f:
            entries = json.load(f)
        if not entries:
            return []

        if em is not None:
            if not os.path.exists(self._faiss_path):
                self.rebuild_index(embed_model=em)
            if os.path.exists(self._faiss_path):
                q_vec = em.encode(
                    [BGE_QUERY_PREFIX + query.strip()],
                    normalize_embeddings=True,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                ).astype(np.float32)
                index = faiss.read_index(self._faiss_path)
                k = min(top_k, len(entries))
                scores, ids = index.search(q_vec, k)
                hits: List[Dict[str, Any]] = []
                for sc, i in zip(scores[0].tolist(), ids[0].tolist()):
                    if i < 0 or i >= len(entries):
                        continue
                    if float(sc) < min_similarity:
                        continue
                    e = entries[i]
                    if e.get("verification_status") != "approved" or not e.get("is_active"):
                        continue
                    hits.append({**e, "similarity": round(float(sc), 4)})
                return hits

        return []


def format_verified_corrections_block(hits: List[Dict[str, Any]]) -> str:
    """Format matched verified corrections cleanly for Gemini prompt injection."""
    if not hits:
        return ""
    lines = [
        "=== VERIFIED REVIEWED CORRECTION MEMORY (MENTOR-APPROVED — CITE SUPPORTING KB PASSAGES [E#] WHEN PRESENT) ==="
    ]
    for idx, h in enumerate(hits, 1):
        cids = ", ".join(h.get("supporting_chunk_ids") or [])
        meta_srcs = [
            f"{m.get('source', '')} ({m.get('section', '')}, {m.get('page_citation', '')})"
            for m in (h.get("source_metadata") or [])
        ]
        lines.append(
            f"[Verified Correction V{idx} | v{h.get('version', 1)} | Reviewer: {h.get('reviewer_id')} | "
            f"Sim: {h.get('similarity')} | Supporting Chunks: {cids or 'Approved External Ref'}]"
        )
        if meta_srcs:
            lines.append("  Sources: " + "; ".join(meta_srcs))
        lines.append(f"  Original Question: {h.get('original_question')}")
        lines.append(f"  Verified Answer: {h.get('corrected_answer')}")
    lines.append("=== END VERIFIED CORRECTION MEMORY ===")
    return "\n".join(lines)
