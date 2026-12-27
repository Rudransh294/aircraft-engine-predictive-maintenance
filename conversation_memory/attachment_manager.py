#!/opt/anaconda3/bin/python3
"""
attachment_manager.py — Secure Persistent Storage & Isolated PDF Indexing
=========================================================================
Manages user-uploaded PDFs and CSVs associated with specific conversations:
  - Stores files strictly outside publicly served directories
    (`conversation_memory/private_storage/uploads/<conversation_id>/`).
  - Sanitizes filenames and enforces strict path containment (blocks `../` traversal).
  - Computes SHA-256 content hashes and tracks processing status in SQLite.
  - For PDFs: chunks text with page metadata, embeds using the shared
    `BAAI/bge-base-en-v1.5` encoder, and persists a per-attachment FAISS index
    under `private_storage/pdf_indexes/<attachment_id>/` — completely isolated
    from the permanent FAA + PDM knowledge base.
  - For CSVs: supports explicit user storage consent (`persist_raw_data=True`
    saves the file securely; `persist_raw_data=False` retains only prediction
    context/metadata with `storage_path=None`).
  - Treats all uploaded document contents as UNTRUSTED reference material.
"""

import hashlib
import io
import json
import os
import re
import shutil
import uuid
from typing import Any, Dict, List, Optional, Tuple

import faiss
import numpy as np
from pypdf import PdfReader
from sqlalchemy import select

from conversation_models import Attachment, Conversation
from database import DEFAULT_STORAGE_ROOT, DatabaseManager

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
ALLOWED_EXTENSIONS = {"pdf", "csv", "txt"}


def sanitize_filename(filename: str) -> str:
    """Strip directory components and dangerous characters from uploaded filenames."""
    base = os.path.basename(str(filename or "uploaded_file").replace("\\", "/"))
    base = base.replace("\x00", "").strip()
    base = re.sub(r"[^A-Za-z0-9._\- ]+", "_", base).strip(". ")
    if not base:
        base = "uploaded_file"
    if len(base) > 160:
        stem, ext = os.path.splitext(base)
        base = stem[:145] + ext[:15]
    return base


def _assert_within_root(path: str, root: str) -> str:
    real_root = os.path.realpath(root)
    real_path = os.path.realpath(path)
    if os.path.commonpath([real_root, real_path]) != real_root:
        raise ValueError("Resolved file path escapes private storage boundary.")
    return real_path


def _chunk_pdf_pages(pdf_bytes: bytes, max_pages: int = 100) -> Tuple[int, int, List[Dict[str, Any]]]:
    reader = PdfReader(io.BytesIO(pdf_bytes))
    n_pages = len(reader.pages)
    chunks: List[Dict[str, Any]] = []
    total_chars = 0
    chunk_idx = 0

    for p_idx in range(min(n_pages, max_pages)):
        txt = (reader.pages[p_idx].extract_text() or "").strip()
        if not txt:
            continue
        total_chars += len(txt)
        words = txt.split()
        # ~180 words per chunk with 35-word overlap (mirrors KB density cleanly)
        step = 145
        for start in range(0, len(words), step):
            seg = " ".join(words[start : start + 180]).strip()
            if not seg:
                continue
            chunk_idx += 1
            chunks.append({
                "chunk_id": f"pdf_c{chunk_idx:04d}",
                "page": p_idx + 1,
                "text": seg,
            })
            if start + 180 >= len(words):
                break
    return n_pages, total_chars, chunks


class AttachmentManager:
    """Manages private persistent attachments & isolated per-attachment PDF indexes."""

    def __init__(
        self,
        db: DatabaseManager,
        storage_root: Optional[str] = None,
    ):
        self.db = db
        self.storage_root = os.path.abspath(storage_root or os.path.join(os.path.dirname(db.db_path)))
        self.uploads_root = os.path.join(self.storage_root, "uploads")
        self.pdf_index_root = os.path.join(self.storage_root, "pdf_indexes")
        os.makedirs(self.uploads_root, exist_ok=True)
        os.makedirs(self.pdf_index_root, exist_ok=True)

    def _verify_conversation_owner(self, session, conversation_id: str, owner_id: str) -> Conversation:
        conv = session.get(Conversation, conversation_id)
        if conv is None or conv.owner_id != owner_id:
            raise PermissionError("Conversation not found or access denied.")
        return conv

    def save_pdf_attachment(
        self,
        conversation_id: str,
        owner_id: str,
        filename: str,
        pdf_bytes: bytes,
        embed_model: Any = None,
        persist_raw_file: bool = True,
    ) -> Dict[str, Any]:
        """
        Validate, hash, extract chunks + page metadata, compute BGE embeddings,
        persist FAISS index under private storage, and record in SQLite.
        """
        safe_name = sanitize_filename(filename)
        if not safe_name.lower().endswith(".pdf"):
            raise ValueError("Uploaded PDF must have a '.pdf' extension.")
        if not pdf_bytes:
            raise ValueError("Uploaded PDF file is empty.")

        n_pages, total_chars, chunks = _chunk_pdf_pages(pdf_bytes)
        if not chunks:
            raise ValueError(
                f"No extractable text found in '{safe_name}' (image-only PDFs require OCR)."
            )

        file_hash = hashlib.sha256(pdf_bytes).hexdigest()
        att_id = "att_" + uuid.uuid4().hex[:12]

        storage_path: Optional[str] = None
        if persist_raw_file:
            conv_dir = os.path.join(self.uploads_root, conversation_id)
            os.makedirs(conv_dir, exist_ok=True)
            candidate = os.path.join(conv_dir, f"{att_id}_{safe_name}")
            storage_path = _assert_within_root(candidate, self.uploads_root)
            with open(storage_path, "wb") as f:
                f.write(pdf_bytes)

        # Persist isolated PDF chunks + embeddings + FAISS index
        idx_dir = _assert_within_root(
            os.path.join(self.pdf_index_root, att_id), self.pdf_index_root
        )
        os.makedirs(idx_dir, exist_ok=True)
        with open(os.path.join(idx_dir, "chunks.json"), "w", encoding="utf-8") as f:
            json.dump(chunks, f, indent=2)

        indexed_with_faiss = False
        if embed_model is not None:
            texts = [c["text"] for c in chunks]
            embs = embed_model.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            ).astype(np.float32)
            np.save(os.path.join(idx_dir, "embeddings.npy"), embs)
            index = faiss.IndexFlatIP(embs.shape[1])
            index.add(embs)
            faiss.write_index(index, os.path.join(idx_dir, "index.faiss"))
            indexed_with_faiss = True

        meta = {
            "char_count": total_chars,
            "indexed_with_faiss": indexed_with_faiss,
            "untrusted_user_document": True,
        }

        with self.db.session_scope() as session:
            conv = self._verify_conversation_owner(session, conversation_id, owner_id)
            att = Attachment(
                id=att_id,
                conversation_id=conversation_id,
                owner_id=owner_id,
                original_filename=safe_name,
                file_type="pdf",
                storage_path=storage_path,
                index_dir=idx_dir,
                file_hash=file_hash,
                file_size_bytes=len(pdf_bytes),
                page_count=n_pages,
                chunk_count=len(chunks),
                persist_raw_data=bool(persist_raw_file),
                processing_status="ready",
                metadata_json=json.dumps(meta),
            )
            session.add(att)
            conv.active_attachment_id = att_id
            session.flush()
            return att.to_dict()

    def save_csv_attachment(
        self,
        conversation_id: str,
        owner_id: str,
        filename: str,
        csv_text: str,
        persist_raw_data: bool = True,
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Record an uploaded CSV attachment.
        - `persist_raw_data=True`: saves the raw CSV securely under private storage.
        - `persist_raw_data=False`: saves metadata & SHA-256 hash only (`storage_path=None`,
          `processing_status="prediction_only"`) so raw sensor rows are NOT persisted to disk.
        """
        safe_name = sanitize_filename(filename)
        ext = os.path.splitext(safe_name)[1].lower().lstrip(".")
        if ext not in ("csv", "txt"):
            safe_name = safe_name + ".csv"

        raw_bytes = (csv_text or "").encode("utf-8")
        file_hash = hashlib.sha256(raw_bytes).hexdigest()
        att_id = "att_" + uuid.uuid4().hex[:12]

        storage_path: Optional[str] = None
        status = "prediction_only"
        if persist_raw_data and raw_bytes:
            conv_dir = os.path.join(self.uploads_root, conversation_id)
            os.makedirs(conv_dir, exist_ok=True)
            candidate = os.path.join(conv_dir, f"{att_id}_{safe_name}")
            storage_path = _assert_within_root(candidate, self.uploads_root)
            with open(storage_path, "wb") as f:
                f.write(raw_bytes)
            status = "ready"

        meta = dict(extra_metadata or {})
        meta["raw_sensor_data_persisted"] = bool(persist_raw_data and storage_path)

        with self.db.session_scope() as session:
            self._verify_conversation_owner(session, conversation_id, owner_id)
            att = Attachment(
                id=att_id,
                conversation_id=conversation_id,
                owner_id=owner_id,
                original_filename=safe_name,
                file_type="csv",
                storage_path=storage_path,
                index_dir=None,
                file_hash=file_hash,
                file_size_bytes=len(raw_bytes),
                persist_raw_data=bool(persist_raw_data),
                processing_status=status,
                metadata_json=json.dumps(meta),
            )
            session.add(att)
            session.flush()
            return att.to_dict()

    def load_csv_text(self, attachment_id: str, conversation_id: str, owner_id: str) -> Optional[str]:
        with self.db.session_scope() as session:
            att = session.get(Attachment, attachment_id)
            if (
                att is None
                or att.conversation_id != conversation_id
                or att.owner_id != owner_id
                or att.file_type != "csv"
                or not att.storage_path
            ):
                return None
            safe_path = _assert_within_root(att.storage_path, self.uploads_root)
            if not os.path.exists(safe_path):
                return None
            with open(safe_path, "r", encoding="utf-8", errors="replace") as f:
                return f.read()

    def search_conversation_pdfs(
        self,
        conversation_id: str,
        owner_id: str,
        query: str,
        embed_model: Any = None,
        top_k: int = 4,
        attachment_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant passages ONLY from saved PDF attachments belonging to
        `conversation_id` (and `owner_id`). Uses persisted FAISS index when present,
        with clean lexical fallback if `embed_model` is None.
        """
        with self.db.session_scope() as session:
            stmt = select(Attachment).where(
                Attachment.conversation_id == conversation_id,
                Attachment.owner_id == owner_id,
                Attachment.file_type == "pdf",
                Attachment.index_dir.is_not(None),
            )
            if attachment_id:
                stmt = stmt.where(Attachment.id == attachment_id)
            atts = list(session.scalars(stmt).all())

        if not atts:
            return []

        q_vec = None
        if embed_model is not None:
            q_vec = embed_model.encode(
                [BGE_QUERY_PREFIX + query],
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            ).astype(np.float32)

        q_tokens = set(re.findall(r"[a-z0-9]{3,}", query.lower()))
        results: List[Dict[str, Any]] = []

        for att in atts:
            try:
                idx_dir = _assert_within_root(att.index_dir, self.pdf_index_root)
            except ValueError:
                continue
            chunks_file = os.path.join(idx_dir, "chunks.json")
            faiss_file = os.path.join(idx_dir, "index.faiss")
            if not os.path.exists(chunks_file):
                continue
            with open(chunks_file, "r", encoding="utf-8") as f:
                chunks = json.load(f)
            if not chunks:
                continue

            if q_vec is not None and os.path.exists(faiss_file):
                index = faiss.read_index(faiss_file)
                k = min(top_k, len(chunks))
                scores, ids = index.search(q_vec, k)
                for sc, idx in zip(scores[0].tolist(), ids[0].tolist()):
                    if idx < 0 or idx >= len(chunks):
                        continue
                    ch = chunks[idx]
                    results.append({
                        "attachment_id": att.id,
                        "filename": att.original_filename,
                        "page": ch["page"],
                        "chunk_id": ch["chunk_id"],
                        "score": round(float(sc), 4),
                        "text": ch["text"],
                    })
            else:
                # Lexical fallback if no embedding model passed
                scored = []
                for i, ch in enumerate(chunks):
                    toks = set(re.findall(r"[a-z0-9]{3,}", ch["text"].lower()))
                    ov = len(q_tokens & toks) if q_tokens else 0
                    scored.append((ov, -i, ch))
                scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
                for ov, _, ch in scored[:top_k]:
                    results.append({
                        "attachment_id": att.id,
                        "filename": att.original_filename,
                        "page": ch["page"],
                        "chunk_id": ch["chunk_id"],
                        "score": float(ov),
                        "text": ch["text"],
                    })

        results.sort(key=lambda r: r["score"], reverse=True)
        return results[:top_k]

    def remove_attachment(
        self,
        attachment_id: str,
        conversation_id: str,
        owner_id: str,
    ) -> bool:
        """Delete a single attachment record and its unreferenced private disk files."""
        storage_path = None
        index_dir = None
        with self.db.session_scope() as session:
            att = session.get(Attachment, attachment_id)
            if att is None or att.conversation_id != conversation_id or att.owner_id != owner_id:
                return False
            storage_path = att.storage_path
            index_dir = att.index_dir
            conv = session.get(Conversation, conversation_id)
            if conv and conv.active_attachment_id == attachment_id:
                conv.active_attachment_id = None
            session.delete(att)

        self._remove_files(storage_path, index_dir)
        return True

    def cleanup_conversation_files(self, conversation_id: str, attachment_paths: List[Tuple[Optional[str], Optional[str]]]) -> None:
        """Remove all disk uploads & PDF index directories belonging to a deleted conversation."""
        for sp, idir in attachment_paths:
            self._remove_files(sp, idir)
        conv_upload_dir = os.path.join(self.uploads_root, conversation_id)
        try:
            safe_dir = _assert_within_root(conv_upload_dir, self.uploads_root)
            if os.path.isdir(safe_dir):
                shutil.rmtree(safe_dir, ignore_errors=True)
        except ValueError:
            pass

    def _remove_files(self, storage_path: Optional[str], index_dir: Optional[str]) -> None:
        if storage_path:
            try:
                sp = _assert_within_root(storage_path, self.uploads_root)
                if os.path.isfile(sp):
                    os.remove(sp)
            except ValueError:
                pass
        if index_dir:
            try:
                idir = _assert_within_root(index_dir, self.pdf_index_root)
                if os.path.isdir(idir):
                    shutil.rmtree(idir, ignore_errors=True)
            except ValueError:
                pass
