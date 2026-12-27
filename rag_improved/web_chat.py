#!/opt/anaconda3/bin/python3
"""
web_chat.py — Unified Web UI for Aero Engine TCN–RAG Diagnostics & Knowledge Chat
=================================================================================
Serves a Gemini-inspired dark UI backed by:
  - Promoted Configuration A Hybrid RAG (`v2_combined_config_A_1932`:
    1,932 FAA + PDM chunks, FAISS 60 + BM25 60 -> RRF 20 -> MiniLM Top 8)
  - `AeroEngineRAGAssistant` (Gemini 3.5 Flash-Lite + deterministic E1..E8 citations)
  - `AeroEngineTCNRAGPipeline` (Retained Phase 2 Multi-Window TCN Ensemble:
    TCN-40 [0.3458] + TCN-60 [0.6542], calibrated 95% conformal intervals,
    causal C-MAPSS sensor drift attribution, and grounded RAG advisory)

Research prototype — NOT a certified operational aircraft maintenance system.

Run:
    python3 rag_improved/web_chat.py
Then open:
    http://127.0.0.1:5050
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch
torch.set_num_threads(1)

import io
import json
import re
import sys
import threading
import time
import traceback
import uuid
from flask import Flask, Response, jsonify, render_template, request, stream_with_context
import pandas as pd
from pypdf import PdfReader

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJ = os.path.abspath(os.path.join(_HERE, ".."))
_TCN_RAG_DIR = os.path.join(_PROJ, "tcn_rag_integration")
_MEM_DIR = os.path.join(_PROJ, "conversation_memory")
_SL_DIR = os.path.join(_PROJ, "self_learning")
for _p in (_HERE, _TCN_RAG_DIR, _MEM_DIR, _SL_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from llm_gemini import AeroEngineRAGAssistant, SYSTEM_INSTRUCTION

app = Flask(__name__, template_folder=os.path.join(_HERE, "templates"))

# Ephemeral in-memory storage for user-uploaded session PDFs (never modifies combined KB)
_PDF_LOCK = threading.Lock()
_PDF_STORE = {}  # pdf_id -> {filename, page_count, snippets: [{page, text}]}


def _extract_pdf_snippets(pdf_bytes: bytes, filename: str, max_pages: int = 80):
    reader = PdfReader(io.BytesIO(pdf_bytes))
    n_pages = len(reader.pages)
    snippets = []
    total_chars = 0
    for p_idx in range(min(n_pages, max_pages)):
        txt = (reader.pages[p_idx].extract_text() or "").strip()
        if not txt:
            continue
        total_chars += len(txt)
        words = txt.split()
        step = 180
        for start in range(0, len(words), step):
            seg = " ".join(words[start : start + 220]).strip()
            if seg:
                snippets.append({"page": p_idx + 1, "text": seg})
    return n_pages, total_chars, snippets


def _rank_pdf_snippets(question: str, snippets, top_n: int = 4):
    q_tokens = set(re.findall(r"[a-z0-9]{3,}", question.lower()))
    if not snippets:
        return []
    scored = []
    for idx, sn in enumerate(snippets):
        s_tokens = set(re.findall(r"[a-z0-9]{3,}", sn["text"].lower()))
        overlap = len(q_tokens & s_tokens) if q_tokens else 0
        scored.append((overlap, -idx, sn))
    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return [x[2] for x in scored[:top_n]]


def _answer_with_pdf(question: str, pdf_record: dict, top_k: int = 8, stream: bool = False):
    """
    Combine unmodified Configuration A retrieval (FAISS 60 + BM25 60 -> RRF 20 ->
    MiniLM Top 8) with top excerpts from an ephemeral user-uploaded PDF.
    Preserves deterministic E1..E8 citation validation for all KB passages.
    """
    from citation_validator import (
        build_evidence_map,
        build_regeneration_feedback,
        format_evidence_for_prompt,
        validate_and_resolve_citations,
    )
    from gemini_client import generate_content_with_retry, stream_content_with_retry
    from google.genai import types

    t0 = time.perf_counter()
    ret = assistant.rag.retrieve(question, top_k=top_k)
    ret_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    ev_map = build_evidence_map(ret.evidence)
    kb_block = format_evidence_for_prompt(ev_map)

    pdf_snips = _rank_pdf_snippets(question, pdf_record["snippets"], top_n=4)
    pdf_lines = [
        f"=== ATTACHED USER PDF EXCERPTS ({pdf_record['filename']} — Ephemeral Session Document) ==="
    ]
    for sn in pdf_snips:
        pdf_lines.append(f"[Uploaded PDF: {pdf_record['filename']}, p. {sn['page']}]\n{sn['text']}")
    pdf_lines.append("=== END ATTACHED USER PDF EXCERPTS ===")
    pdf_block = "\n\n".join(pdf_lines)

    user_prompt = (
        f"{pdf_block}\n\n"
        f"RETRIEVED KNOWLEDGE BASE EVIDENCE (cite ONLY using [E1]..[E{len(ev_map)}]):\n\n"
        f"{kb_block}\n\n"
        f"USER QUESTION:\n{question}\n\n"
        "Answer using both the Attached User PDF Excerpts (cite as `[Uploaded PDF: <filename>, p. <page>]`) "
        "and the Retrieved Knowledge Base Evidence (cite ONLY as `[E1]`..`[E8]` in separate brackets). "
        "Clearly distinguish facts from the uploaded PDF versus the FAA/PDM knowledge base."
    )
    cfg = types.GenerateContentConfig(
        system_instruction=SYSTEM_INSTRUCTION,
        temperature=0.0,
        max_output_tokens=2048,
    )

    if not stream:
        t_llm = time.perf_counter()
        res1 = generate_content_with_retry(
            client=assistant.client, model=assistant.model, contents=user_prompt, config=cfg
        )
        raw_text = res1.text
        val = validate_and_resolve_citations(raw_text, ev_map, flag_invalid=True, citation_style="numbered")
        regenerated = False
        faa_flags = val.claim_support_assessment.get("faa_misattribution_flags") or []
        if (not val.valid and val.invalid_citations) or faa_flags:
            fb = build_regeneration_feedback(val.invalid_citations, ev_map, faa_misattribution_flags=faa_flags)
            res2 = generate_content_with_retry(
                client=assistant.client,
                model=res1.model,
                contents=f"{user_prompt}\n\n--- PREVIOUS DRAFT ---\n{raw_text}\n\n--- CORRECTION ---\n{fb}",
                config=cfg,
            )
            raw_text = res2.text
            val = validate_and_resolve_citations(raw_text, ev_map, flag_invalid=True, citation_style="numbered")
            regenerated = True
        llm_ms = round((time.perf_counter() - t_llm) * 1000.0, 2)
        return {
            "question": question,
            "answer": val.resolved_text,
            "evidence": [e.to_dict() for e in ret.evidence],
            "pdf_filename": pdf_record["filename"],
            "pdf_pages_used": sorted(set(s["page"] for s in pdf_snips)),
            "citation_validation": val.summary_dict(regenerated=regenerated),
            "model": assistant.model,
            "retrieval_latency_ms": ret_ms,
            "generation_latency_ms": llm_ms,
        }

    def _gen():
        yield {
            "type": "retrieval",
            "evidence": [e.to_dict() for e in ret.evidence],
            "pdf_filename": pdf_record["filename"],
            "pdf_pages_used": sorted(set(s["page"] for s in pdf_snips)),
            "retrieval_latency_ms": ret_ms,
        }
        t_llm = time.perf_counter()
        raw_text = ""
        used_model = assistant.model
        for evt in stream_content_with_retry(
            client=assistant.client, model=assistant.model, contents=user_prompt, config=cfg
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
            fb = build_regeneration_feedback(val.invalid_citations, ev_map, faa_misattribution_flags=faa_flags)
            res2 = generate_content_with_retry(
                client=assistant.client,
                model=used_model,
                contents=f"{user_prompt}\n\n--- PREVIOUS DRAFT ---\n{raw_text}\n\n--- CORRECTION ---\n{fb}",
                config=cfg,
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
            "model": assistant.model,
            "retrieval_latency_ms": ret_ms,
            "generation_latency_ms": llm_ms,
        }

    return _gen()

# Initialize RAG + Gemini once at server startup
print("[AeroEngineChat] Loading Combined RAG indexes and Gemini client...", flush=True)
assistant = AeroEngineRAGAssistant(verbose=False)
print(
    f"[AeroEngineChat] RAG Ready — model={assistant.model}, "
    f"chunks={len(assistant.rag.retriever.chunks)}, "
    f"config={assistant.rag.config.get('config_version')}",
    flush=True,
)

# Initialize Persistent Conversation Memory & Self-Improving Learning Framework
from database import DatabaseManager
from attachment_manager import AttachmentManager
from conversation_manager import ConversationManager
from memory_manager import ConversationMemoryManager
from correction_memory import VerifiedCorrectionMemory
from admin_learning_ui import create_self_learning_blueprint

db_manager = DatabaseManager()
att_manager = AttachmentManager(db=db_manager)
conv_manager = ConversationManager(db=db_manager, attachments=att_manager)
correction_memory = VerifiedCorrectionMemory(
    db=db_manager,
    embed_model=getattr(assistant.rag.retriever, "embed_model", None),
)
memory_manager = ConversationMemoryManager(
    db=db_manager,
    conv_manager=conv_manager,
    att_manager=att_manager,
    rag_assistant=assistant,
    correction_memory=correction_memory,
)
self_learning_bp = create_self_learning_blueprint(
    db=db_manager,
    rag_assistant=assistant,
    correction_memory=correction_memory,
)
app.register_blueprint(self_learning_bp)
print(
    f"[AeroEngineChat] Persistent Memory & Self-Learning Ready — db={db_manager.db_path}",
    flush=True,
)


def _get_owner_id() -> str:
    raw = (request.headers.get("X-User-Id") or "local_default").strip()
    cleaned = re.sub(r"[^A-Za-z0-9_\-\.]", "", raw)[:64]
    return cleaned or "local_default"


# Initialize TCN-RAG integrated pipeline sharing the already-loaded RAG assistant
tcn_rag_pipeline = None
tcn_init_error = None
custom_engine_enabled = False
try:
    from tcn_rag_pipeline import AeroEngineTCNRAGPipeline
    from custom_engine_ui import create_custom_engine_blueprint
    tcn_rag_pipeline = AeroEngineTCNRAGPipeline(rag_assistant=assistant, verbose=False)
    custom_bp = create_custom_engine_blueprint(
        rag_assistant=assistant,
        conv_manager=conv_manager,
        att_manager=att_manager,
    )
    app.register_blueprint(custom_bp)
    custom_engine_enabled = True
    print(
        "[AeroEngineChat] TCN-RAG & Custom Engine RUL Prediction Ready — "
        "Existing_Ensemble (TCN-40 + TCN-60, ema_10, 95% conformal, OOD validation)",
        flush=True,
    )
except Exception as exc:
    tcn_init_error = str(exc)
    print(f"[AeroEngineChat] WARNING: TCN-RAG unavailable ({exc})", flush=True)


@app.route("/")
def index():
    return render_template(
        "chat.html",
        model_name=assistant.model,
        chunk_count=len(assistant.rag.retriever.chunks),
        config_version=assistant.rag.config.get("config_version", "v2_combined_config_A_1932"),
        retrieval_mode=assistant.rag.config.get("mode", "hybrid+rerank"),
        tcn_enabled=(tcn_rag_pipeline is not None),
        custom_engine_enabled=custom_engine_enabled,
    )


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "model": assistant.model,
        "chunks": len(assistant.rag.retriever.chunks),
        "config_version": assistant.rag.config.get("config_version"),
        "mode": assistant.rag.config.get("mode"),
        "tcn_integrated": tcn_rag_pipeline is not None,
        "custom_engine_enabled": custom_engine_enabled,
        "persistent_memory": True,
        "self_learning_enabled": True,
        "tcn_model": (
            "Existing_Ensemble (TCN-40 [0.3458] + TCN-60 [0.6542], ema_10)"
            if tcn_rag_pipeline is not None
            else None
        ),
    })


# ── Persistent Conversation History & Management Endpoints ───────────────────

@app.route("/api/conversations", methods=["GET"])
def list_conversations_api():
    owner_id = _get_owner_id()
    q = request.args.get("q", default="", type=str)
    return jsonify(conv_manager.list_conversations(owner_id=owner_id, search_query=q))


@app.route("/api/conversations", methods=["POST"])
def create_conversation_api():
    owner_id = _get_owner_id()
    data = request.get_json(silent=True) or {}
    conv = conv_manager.create_conversation(owner_id=owner_id, title=data.get("title"))
    return jsonify(conv), 201


@app.route("/api/conversations/<conversation_id>", methods=["GET"])
def get_conversation_api(conversation_id: str):
    owner_id = _get_owner_id()
    try:
        return jsonify(conv_manager.get_conversation_detail(conversation_id, owner_id=owner_id))
    except PermissionError as exc:
        return jsonify({"error": str(exc)}), 404


@app.route("/api/conversations/<conversation_id>", methods=["PATCH"])
def rename_conversation_api(conversation_id: str):
    owner_id = _get_owner_id()
    data = request.get_json(silent=True) or {}
    new_title = (data.get("title") or "").strip()
    if not new_title:
        return jsonify({"error": "Missing required field: title"}), 400
    try:
        return jsonify(conv_manager.rename_conversation(conversation_id, owner_id=owner_id, new_title=new_title))
    except PermissionError as exc:
        return jsonify({"error": str(exc)}), 404
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/conversations/<conversation_id>", methods=["DELETE"])
def delete_conversation_api(conversation_id: str):
    owner_id = _get_owner_id()
    ok = conv_manager.delete_conversation(conversation_id, owner_id=owner_id)
    if not ok:
        return jsonify({"error": "Conversation not found or access denied."}), 404
    return jsonify({"deleted": True, "conversation_id": conversation_id})


@app.route("/api/conversations", methods=["DELETE"])
def clear_all_conversations_api():
    owner_id = _get_owner_id()
    count = conv_manager.clear_all_conversations(owner_id=owner_id)
    return jsonify({"cleared": True, "deleted_count": count})


@app.route("/api/conversations/<conversation_id>/export", methods=["GET"])
def export_conversation_api(conversation_id: str):
    owner_id = _get_owner_id()
    fmt = request.args.get("format", default="json", type=str)
    try:
        body, mime, fname = conv_manager.export_conversation(conversation_id, owner_id=owner_id, fmt=fmt)
        return Response(
            body,
            mimetype=mime,
            headers={"Content-Disposition": f'attachment; filename="{fname}"'},
        )
    except PermissionError as exc:
        return jsonify({"error": str(exc)}), 404


@app.route("/api/conversations/<conversation_id>/attachments/<attachment_id>", methods=["DELETE"])
def delete_attachment_api(conversation_id: str, attachment_id: str):
    owner_id = _get_owner_id()
    ok = att_manager.remove_attachment(attachment_id, conversation_id=conversation_id, owner_id=owner_id)
    if not ok:
        return jsonify({"error": "Attachment not found or access denied."}), 404
    return jsonify({"deleted": True, "attachment_id": attachment_id})


@app.route("/api/conversations/<conversation_id>/engine-context", methods=["DELETE"])
def detach_engine_context_api(conversation_id: str):
    owner_id = _get_owner_id()
    try:
        conv_manager.clear_active_engine_context(conversation_id, owner_id=owner_id)
        return jsonify({"detached": True, "conversation_id": conversation_id})
    except PermissionError as exc:
        return jsonify({"error": str(exc)}), 404


# ── Pure RAG & Persistent Conversational Chat Endpoints ──────────────────────

@app.route("/api/pdf/upload", methods=["POST"])
def pdf_upload():
    if "file" not in request.files:
        return jsonify({"error": "Missing PDF file under form field 'file'."}), 400
    f = request.files["file"]
    filename = f.filename or "document.pdf"
    if not filename.lower().endswith(".pdf"):
        return jsonify({"error": "Only PDF (.pdf) files are supported here."}), 400
    try:
        raw = f.read()
        conv_id = (request.form.get("conversation_id") or "").strip() or None
        persist_flag = (request.form.get("persist") or "").strip().lower() in ("1", "true", "yes")
        persist_raw_file = (request.form.get("persist_raw_file") or "true").strip().lower() in ("1", "true", "yes")

        if conv_id or persist_flag:
            owner_id = _get_owner_id()
            conv_obj = conv_manager.ensure_conversation(conv_id, owner_id=owner_id)
            embed_model = getattr(assistant.rag.retriever, "embed_model", None)
            att = att_manager.save_pdf_attachment(
                conversation_id=conv_obj["id"],
                owner_id=owner_id,
                filename=filename,
                pdf_bytes=raw,
                embed_model=embed_model,
                persist_raw_file=persist_raw_file,
            )
            return jsonify({
                "pdf_id": att["id"],
                "attachment_id": att["id"],
                "conversation_id": conv_obj["id"],
                "filename": att["original_filename"],
                "page_count": att["page_count"],
                "snippet_count": att["chunk_count"],
                "chunk_count": att["chunk_count"],
                "file_hash": att["file_hash"],
                "persisted": True,
                "attachment": att,
            })

        # Legacy ephemeral path (when conversation_id is omitted)
        n_pages, total_chars, snippets = _extract_pdf_snippets(raw, filename)
        if not snippets:
            return jsonify({"error": f"No extractable text found in '{filename}' (scanned image-only PDFs are not supported without OCR)."}), 400
        pdf_id = "pdf_" + uuid.uuid4().hex[:10]
        with _PDF_LOCK:
            if len(_PDF_STORE) >= 40:
                oldest = next(iter(_PDF_STORE))
                del _PDF_STORE[oldest]
            _PDF_STORE[pdf_id] = {
                "filename": filename,
                "page_count": n_pages,
                "char_count": total_chars,
                "snippets": snippets,
            }
        return jsonify({
            "pdf_id": pdf_id,
            "filename": filename,
            "page_count": n_pages,
            "snippet_count": len(snippets),
            "char_count": total_chars,
            "persisted": False,
        })
    except PermissionError as exc:
        return jsonify({"error": str(exc)}), 404
    except Exception as exc:
        traceback.print_exc()
        return jsonify({"error": f"Failed to read PDF: {exc}"}), 400


@app.route("/api/pdf/<pdf_id>", methods=["DELETE"])
def pdf_delete(pdf_id: str):
    with _PDF_LOCK:
        _PDF_STORE.pop(pdf_id, None)
    return jsonify({"deleted": True, "pdf_id": pdf_id})


@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    question = (data.get("question") or "").strip()
    default_k = int(assistant.rag.config.get("top_k_default", 8))
    top_k = max(1, min(10, int(data.get("top_k", default_k))))
    pdf_id = data.get("pdf_id")
    conv_id = data.get("conversation_id")
    persist = bool(data.get("persist", False))

    if not question:
        return jsonify({"error": "Please enter a question."}), 400

    try:
        if conv_id or persist:
            owner_id = _get_owner_id()
            conv_obj = conv_manager.ensure_conversation(conv_id, owner_id=owner_id)
            out = memory_manager.chat_turn(
                conversation_id=conv_obj["id"],
                owner_id=owner_id,
                user_question=question,
                top_k=top_k,
                is_new_prediction=bool(data.get("is_new_prediction", False)),
                pdf_attachment_id=data.get("pdf_attachment_id") or (pdf_id if str(pdf_id or "").startswith("att_") else None),
                user_metadata=data.get("user_metadata"),
                assistant_extra_metadata=data.get("assistant_metadata"),
                save_user_message=bool(data.get("save_user_message", True)),
            )
            return jsonify(out)

        if pdf_id:
            with _PDF_LOCK:
                pdf_rec = _PDF_STORE.get(pdf_id)
            if pdf_rec:
                return jsonify(_answer_with_pdf(question, pdf_rec, top_k=top_k, stream=False))
        result = assistant.answer(question, top_k=top_k)
        return jsonify(result.to_dict())
    except PermissionError as exc:
        return jsonify({"error": str(exc)}), 404
    except Exception as exc:
        traceback.print_exc()
        return jsonify({"error": str(exc)}), 500


@app.route("/api/chat/stream", methods=["POST"])
def chat_stream():
    data = request.get_json(silent=True) or {}
    question = (data.get("question") or "").strip()
    default_k = int(assistant.rag.config.get("top_k_default", 8))
    top_k = max(1, min(10, int(data.get("top_k", default_k))))
    pdf_id = data.get("pdf_id")
    conv_id = data.get("conversation_id")
    persist = bool(data.get("persist", False))

    if not question:
        return jsonify({"error": "Please enter a question."}), 400

    if conv_id or persist:
        owner_id = _get_owner_id()
        try:
            conv_obj = conv_manager.ensure_conversation(conv_id, owner_id=owner_id)
        except PermissionError as exc:
            return jsonify({"error": str(exc)}), 404

        def persisted_stream():
            try:
                for event in memory_manager.stream_chat_turn(
                    conversation_id=conv_obj["id"],
                    owner_id=owner_id,
                    user_question=question,
                    top_k=top_k,
                    is_new_prediction=bool(data.get("is_new_prediction", False)),
                    pdf_attachment_id=data.get("pdf_attachment_id") or (pdf_id if str(pdf_id or "").startswith("att_") else None),
                    user_metadata=data.get("user_metadata"),
                    assistant_extra_metadata=data.get("assistant_metadata"),
                    save_user_message=bool(data.get("save_user_message", True)),
                ):
                    yield f"data: {json.dumps(event)}\n\n"
            except Exception as exc:
                traceback.print_exc()
                yield f"data: {json.dumps({'type': 'error', 'error': str(exc)})}\n\n"

        return Response(
            stream_with_context(persisted_stream()),
            mimetype="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    pdf_rec = None
    if pdf_id:
        with _PDF_LOCK:
            pdf_rec = _PDF_STORE.get(pdf_id)

    def event_stream():
        try:
            gen = (
                _answer_with_pdf(question, pdf_rec, top_k=top_k, stream=True)
                if pdf_rec is not None
                else assistant.stream_answer(question, top_k=top_k)
            )
            for event in gen:
                yield f"data: {json.dumps(event)}\n\n"
        except Exception as exc:
            traceback.print_exc()
            yield f"data: {json.dumps({'type': 'error', 'error': str(exc)})}\n\n"

    return Response(
        stream_with_context(event_stream()),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ── Integrated TCN–RAG Engine Diagnostics Endpoints ───────────────────────────

def _require_tcn():
    if tcn_rag_pipeline is None:
        return jsonify({"error": f"TCN-RAG pipeline unavailable: {tcn_init_error}"}), 503
    return None


@app.route("/api/tcn/fleet", methods=["GET"])
def tcn_fleet():
    err = _require_tcn()
    if err is not None:
        return err
    try:
        return jsonify(tcn_rag_pipeline.predictor.get_fd001_fleet_summary())
    except Exception as exc:
        traceback.print_exc()
        return jsonify({"error": str(exc)}), 500


@app.route("/api/tcn/predict/<int:engine_id>", methods=["GET"])
def tcn_predict(engine_id: int):
    err = _require_tcn()
    if err is not None:
        return err
    cycle_arg = request.args.get("cycle", default=None, type=int)
    try:
        pred = tcn_rag_pipeline.predictor.predict_fd001_engine(
            engine_id=engine_id,
            max_cycle=cycle_arg,
            include_trajectory=True,
        )
        return jsonify(pred.to_dict())
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        traceback.print_exc()
        return jsonify({"error": str(exc)}), 500


def _build_retrieval_trace_from_evidence(evidence_list: list) -> dict:
    """Build read-only retrieval telemetry dict from serialized EvidenceChunk dicts."""
    evs = evidence_list or []
    return {
        "retrieved_chunk_ids": [e.get("chunk_id") for e in evs if e.get("chunk_id")],
        "faiss_rankings": {
            e["chunk_id"]: e.get("scores", {}).get("faiss_rank")
            for e in evs
            if e.get("chunk_id") and e.get("scores", {}).get("faiss_rank") is not None
        },
        "bm25_rankings": {
            e["chunk_id"]: e.get("scores", {}).get("bm25_rank")
            for e in evs
            if e.get("chunk_id") and e.get("scores", {}).get("bm25_rank") is not None
        },
        "rrf_scores": {
            e["chunk_id"]: e.get("scores", {}).get("rrf_score")
            for e in evs
            if e.get("chunk_id") and e.get("scores", {}).get("rrf_score") is not None
        },
        "cross_encoder_scores": {
            e["chunk_id"]: e.get("scores", {}).get("rerank_score")
            for e in evs
            if e.get("chunk_id") and e.get("scores", {}).get("rerank_score") is not None
        },
        "final_context_chunks": [
            {
                "evidence_id": f"E{e.get('rank')}",
                "chunk_id": e.get("chunk_id"),
                "source": e.get("source"),
                "section": e.get("section"),
                "page_citation": e.get("page_citation"),
                "scores": e.get("scores") or {},
            }
            for e in evs
        ],
        "rag_config_version": assistant.rag.config.get("config_version", "v2_combined_config_A_1932"),
    }


def _persist_fd001_diagnosis(
    conv_id: str,
    owner_id: str,
    tp: dict,
    user_prompt: str,
    advisory_text: str,
    citations: list,
    extra_meta: dict,
):
    """Save FD001 TCN diagnosis EngineContext, TCNPrediction, messages & citations to SQLite."""
    ctx, pred = conv_manager.save_engine_context_and_prediction(
        conversation_id=conv_id,
        owner_id=owner_id,
        engine_id=int(tp["engine_id"]),
        source_kind="fd001_fleet",
        dataset_or_checkpoint="fd001_ensemble_v2",
        model_version=str(tp.get("model_name") or "Existing_Ensemble (TCN-40 + TCN-60, ema_10)"),
        selected_cycle=int(tp.get("observed_cycles") or 0),
        cycles_supplied=int(tp.get("observed_cycles") or 0),
        success=True,
        pred_rul_cycles=tp.get("pred_rul_cycles"),
        pred_rul_capped=tp.get("pred_rul_capped"),
        rul_unit="operating cycles",
        uncertainty_calibrated=True,
        mc_std=tp.get("mc_std"),
        conformal_90_low=tp.get("conformal_90_low"),
        conformal_90_high=tp.get("conformal_90_high"),
        conformal_95_low=tp.get("conformal_95_low"),
        conformal_95_high=tp.get("conformal_95_high"),
        risk_level=tp.get("risk_level"),
        degradation_slope=tp.get("degradation_slope_per_cycle"),
        member_predictions={"TCN_40": tp.get("pred_tcn40"), "TCN_60": tp.get("pred_tcn60")},
        rul_trajectory=tp.get("trajectory"),
        credentials={"data_source": "simulated", "engine_id": f"FD001-{tp['engine_id']}"},
        validation={"structural_status": "COMPATIBLE", "data_quality_status": "PASS", "distribution_status": "IN_DISTRIBUTION"},
        distribution={"status": "IN_DISTRIBUTION", "summary": "NASA C-MAPSS test_FD001 engine."},
        sensor_trends=tp.get("top_drifting_sensors"),
        limitations=[
            "Trained exclusively on simulated NASA C-MAPSS FD001 trajectories (single sea-level condition, HPC fault mode).",
            "Experimental research prototype — NOT for aircraft airworthiness or return-to-service decisions.",
        ],
    )
    conv_manager.add_message(
        conversation_id=conv_id,
        owner_id=owner_id,
        role="user",
        content=user_prompt,
        metadata={"tags": [f"Engine #{tp['engine_id']} · FD001"]},
    )
    asst_meta = dict(extra_meta)
    asst_meta["tcn_prediction"] = tp
    asst_meta["prediction_id"] = pred["id"]
    asst_meta["engine_context_id"] = ctx["id"]
    saved_asst = conv_manager.add_message(
        conversation_id=conv_id,
        owner_id=owner_id,
        role="assistant",
        content=advisory_text,
        metadata=asst_meta,
        citations=citations,
    )
    return conv_manager.get_conversation_detail(conv_id, owner_id=owner_id)["conversation"], ctx, pred, saved_asst["id"]


@app.route("/api/tcn/diagnose", methods=["POST"])
def tcn_diagnose():
    err = _require_tcn()
    if err is not None:
        return err
    data = request.get_json(silent=True) or {}
    engine_id = data.get("engine_id")
    if engine_id is None:
        return jsonify({"error": "Missing required field: engine_id"}), 400
    cycle = data.get("cycle")
    cycle_val = int(cycle) if cycle not in (None, "") else None
    question = (data.get("question") or "").strip() or None
    default_k = int(assistant.rag.config.get("top_k_default", 8))
    top_k = max(1, min(10, int(data.get("top_k", default_k))))
    conv_id = data.get("conversation_id")
    persist = bool(data.get("persist", False))

    try:
        res = tcn_rag_pipeline.analyze_engine(
            engine_id=int(engine_id),
            max_cycle=cycle_val,
            user_question=question,
            top_k=top_k,
        )
        out = res.to_dict()
        if conv_id or persist:
            owner_id = _get_owner_id()
            conv_obj = conv_manager.ensure_conversation(conv_id, owner_id=owner_id)
            prompt_lbl = question or f"Predict the RUL and run diagnostics for Engine #{int(engine_id)}"
            cites_with_text = []
            ev_by_cid = {e["chunk_id"]: e.get("text", "") for e in out.get("evidence", [])}
            for c in out.get("citations", []):
                cites_with_text.append({**c, "text": ev_by_cid.get(c["chunk_id"], "")})
            conv_after, ctx, pred, asst_msg_id = _persist_fd001_diagnosis(
                conv_id=conv_obj["id"],
                owner_id=owner_id,
                tp=out["tcn_prediction"],
                user_prompt=prompt_lbl,
                advisory_text=out["advisory"],
                citations=cites_with_text,
                extra_meta={
                    "citation_validation": out.get("citation_validation"),
                    "tcn_latency_ms": out.get("tcn_latency_ms"),
                    "retrieval_latency_ms": out.get("retrieval_latency_ms"),
                    "llm_latency_ms": out.get("llm_latency_ms"),
                    "model": assistant.model,
                    "rag_config_version": assistant.rag.config.get("config_version", "v2_combined_config_A_1932"),
                    "retrieval_trace": _build_retrieval_trace_from_evidence(out.get("evidence", [])),
                },
            )
            out["conversation_id"] = conv_obj["id"]
            out["conversation"] = conv_after
            out["message_id"] = asst_msg_id
            out["engine_context_id"] = ctx["id"]
            out["prediction_id"] = pred["id"]
        return jsonify(out)
    except PermissionError as exc:
        return jsonify({"error": str(exc)}), 404
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        traceback.print_exc()
        return jsonify({"error": str(exc)}), 500


@app.route("/api/tcn/diagnose/stream", methods=["POST"])
def tcn_diagnose_stream():
    err = _require_tcn()
    if err is not None:
        return err
    data = request.get_json(silent=True) or {}
    engine_id = data.get("engine_id")
    if engine_id is None:
        return jsonify({"error": "Missing required field: engine_id"}), 400
    cycle = data.get("cycle")
    cycle_val = int(cycle) if cycle not in (None, "") else None
    question = (data.get("question") or "").strip() or None
    default_k = int(assistant.rag.config.get("top_k_default", 8))
    top_k = max(1, min(10, int(data.get("top_k", default_k))))
    conv_id = data.get("conversation_id")
    persist = bool(data.get("persist", False))
    owner_id = _get_owner_id()

    target_conv_id = None
    if conv_id or persist:
        try:
            target_conv_id = conv_manager.ensure_conversation(conv_id, owner_id=owner_id)["id"]
        except PermissionError as exc:
            return jsonify({"error": str(exc)}), 404

    def event_stream():
        captured_tp = None
        captured_ev = []
        captured_answer = None
        captured_cites = []
        captured_val = None
        try:
            for event in tcn_rag_pipeline.stream_analyze_engine(
                engine_id=int(engine_id),
                max_cycle=cycle_val,
                user_question=question,
                top_k=top_k,
            ):
                etype = event.get("type")
                if etype == "tcn":
                    captured_tp = event.get("tcn_prediction")
                elif etype == "retrieval":
                    captured_ev = event.get("evidence") or []
                elif etype == "resolved":
                    captured_answer = event.get("answer")
                    captured_cites = event.get("citations") or []
                    captured_val = event.get("citation_validation")
                elif etype == "done" and target_conv_id and captured_tp and captured_answer is not None:
                    ev_by_cid = {e["chunk_id"]: e.get("text", "") for e in captured_ev}
                    cites_full = [{**c, "text": ev_by_cid.get(c["chunk_id"], "")} for c in captured_cites]
                    prompt_lbl = question or f"Predict the RUL and run diagnostics for Engine #{int(engine_id)}"
                    conv_after, ctx, pred, asst_msg_id = _persist_fd001_diagnosis(
                        conv_id=target_conv_id,
                        owner_id=owner_id,
                        tp=captured_tp,
                        user_prompt=prompt_lbl,
                        advisory_text=captured_answer,
                        citations=cites_full,
                        extra_meta={
                            "citation_validation": captured_val,
                            "tcn_latency_ms": event.get("tcn_latency_ms"),
                            "retrieval_latency_ms": event.get("retrieval_latency_ms"),
                            "llm_latency_ms": event.get("llm_latency_ms"),
                            "model": assistant.model,
                            "rag_config_version": assistant.rag.config.get("config_version", "v2_combined_config_A_1932"),
                            "retrieval_trace": _build_retrieval_trace_from_evidence(captured_ev),
                        },
                    )
                    event = {
                        **event,
                        "conversation_id": target_conv_id,
                        "conversation": conv_after,
                        "message_id": asst_msg_id,
                        "engine_context_id": ctx["id"],
                        "prediction_id": pred["id"],
                    }
                yield f"data: {json.dumps(event)}\n\n"
        except Exception as exc:
            traceback.print_exc()
            yield f"data: {json.dumps({'type': 'error', 'error': str(exc)})}\n\n"

    return Response(
        stream_with_context(event_stream()),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.route("/api/tcn/diagnose/csv", methods=["POST"])
def tcn_diagnose_csv():
    err = _require_tcn()
    if err is not None:
        return err
    if "file" not in request.files:
        return jsonify({"error": "Missing CSV upload under form field 'file'."}), 400
    f = request.files["file"]
    engine_id = request.form.get("engine_id", default=None, type=int)
    question = (request.form.get("question") or "").strip() or None
    top_k = max(1, min(10, request.form.get("top_k", default=8, type=int)))
    try:
        df = pd.read_csv(io.BytesIO(f.read()))
        res = tcn_rag_pipeline.analyze_custom_dataframe(
            df=df,
            engine_id=engine_id,
            user_question=question,
            top_k=top_k,
            dataset_source=f.filename or "Uploaded CSV",
        )
        return jsonify(res.to_dict())
    except Exception as exc:
        traceback.print_exc()
        return jsonify({"error": str(exc)}), 400


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5050"))
    print(f"[AeroEngineChat] Open http://127.0.0.1:{port} in your browser", flush=True)
    app.run(host="127.0.0.1", port=port, debug=False, threaded=True)
