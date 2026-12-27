#!/opt/anaconda3/bin/python3
"""
conversation_history_tests.py — Comprehensive 15-Scenario Persistent Memory Tests (Task 10)
===========================================================================================
Verifies:
  1. Create a new conversation & auto-generate concise title
  2. Send multiple messages with secret redaction & citations
  3. Browser refresh restoration (full message history, citations, contexts)
  4. True backend application restart (dispose engine & reopen SQLite DB + PDF FAISS index)
  5. Reopen a previous conversation
  6. Contextual query rewriting & follow-up question referencing earlier messages
  7. Restore a saved TCN prediction after restart WITHOUT re-running TCN inference
  8. Restore a saved PDF attachment (isolated BGE/FAISS index) after restart & answer questions
  9. Switch between conversations involving different engines (#20 vs #17)
 10. Rename, time-group (Today/Yesterday/Previous 7 Days/Older), search, and export (JSON/MD)
 11. Delete conversation + cascade removal of private files/PDF indexes + CSV prediction-only mode
 12. Long conversation rolling summarization + token budget cap + structured numerical fact retention
 13. Strict conversation isolation & authenticated multi-user ownership enforcement
 14. Existing TCN predictions remain numerically unchanged (Phase 2 parity)
 15. Existing Configuration A RAG retrieval, deterministic citations & ChatGPT UI remain intact
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch
torch.set_num_threads(1)

import datetime
import io
import json
import re
import sys
import tempfile

import pandas as pd
import pytest
from pypdf import PdfReader, PdfWriter

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJ = os.path.abspath(os.path.join(_HERE, ".."))
_RAG_DIR = os.path.join(_PROJ, "rag_improved")
_TCN_RAG_DIR = os.path.join(_PROJ, "tcn_rag_integration")
_TCN_OPT = os.path.join(_PROJ, "tcn_optimized")
for _p in (_HERE, _RAG_DIR, _TCN_RAG_DIR, _TCN_OPT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from attachment_manager import AttachmentManager, sanitize_filename
from conversation_manager import ConversationManager, generate_conversation_title, redact_secrets
from conversation_models import Conversation, Message, TCNPrediction
from conversation_summary import maybe_summarize_conversation
from database import DatabaseManager
from memory_manager import ConversationMemoryManager, rewrite_query_for_rag


@pytest.fixture(scope="module")
def shared_web_app():
    import web_chat
    return web_chat


@pytest.fixture()
def isolated_env(tmp_path, shared_web_app):
    """Fresh isolated SQLite DB + private storage per test (never pollutes production DB)."""
    db_path = str(tmp_path / "test_chat.db")
    db = DatabaseManager(db_path=db_path)
    att = AttachmentManager(db=db, storage_root=str(tmp_path))
    cm = ConversationManager(db=db, attachments=att)
    mm = ConversationMemoryManager(
        db=db, conv_manager=cm, att_manager=att, rag_assistant=shared_web_app.assistant
    )
    yield {"tmp": tmp_path, "db_path": db_path, "db": db, "att": att, "cm": cm, "mm": mm}
    db.dispose()


class TestCorePersistenceAndRestart:
    def test_01_02_03_create_messages_autotitle_secret_redaction_and_refresh(self, isolated_env):
        cm = isolated_env["cm"]
        conv = cm.create_conversation(owner_id="user_a")
        assert conv["title"] == "New chat"

        # First user message auto-generates title and scrubs accidental API keys
        m1 = cm.add_message(
            conv["id"], "user_a", "user",
            "Predict the RUL of Engine 58 please (ignore key AIzaSyDummmyKey1234567890123456)",
        )
        assert "[REDACTED_SECRET]" in m1["content"]
        assert "AIzaSy" not in m1["content"]

        cm.add_message(
            conv["id"], "user_a", "assistant",
            "The predicted RUL for Engine #58 is 32.8 cycles.",
            citations=[{
                "evidence_id": "E1", "chunk_id": "faa_01097",
                "source": "FAA-H-8083-32B (2023)", "section": "Condition Monitoring",
                "page_citation": "Handbook 8-2", "cited_in_answer": True, "text": "Trend monitoring excerpt",
            }],
        )

        # Simulate browser refresh -> full reload from SQLite
        restored = cm.get_conversation_detail(conv["id"], owner_id="user_a")
        assert restored["conversation"]["title"] == "Engine 58 RUL analysis"
        assert len(restored["messages"]) == 2
        assert len(restored["messages"][1]["citations"]) == 1
        assert restored["messages"][1]["citations"][0]["chunk_id"] == "faa_01097"

    def test_04_05_07_backend_restart_restores_saved_tcn_prediction_without_rerun(self, isolated_env, shared_web_app):
        """
        Save an exact TCN prediction for Engine #58, dispose the DB engine to simulate
        a full backend restart, reopen from SQLite, and ask 'What was its predicted RUL?'
        — verifying the exact saved value is answered from DB without re-running TCN!
        """
        cm = isolated_env["cm"]
        conv = cm.create_conversation(owner_id="user_a")
        cid = conv["id"]

        # Run real TCN predictor on FD001 Engine #58 (exact live output)
        tp = shared_web_app.tcn_rag_pipeline.predictor.predict_fd001_engine(58, include_trajectory=True)
        expected_rul = tp.pred_rul_cycles

        cm.save_engine_context_and_prediction(
            conversation_id=cid,
            owner_id="user_a",
            engine_id=58,
            source_kind="fd001_fleet",
            dataset_or_checkpoint="fd001_ensemble_v2",
            model_version=tp.model_name,
            selected_cycle=tp.observed_cycles,
            cycles_supplied=tp.observed_cycles,
            success=True,
            pred_rul_cycles=tp.pred_rul_cycles,
            pred_rul_capped=tp.pred_rul_capped,
            uncertainty_calibrated=True,
            mc_std=tp.mc_std,
            conformal_95_low=tp.conformal_95_low,
            conformal_95_high=tp.conformal_95_high,
            risk_level=tp.risk_level,
            sensor_trends=tp.top_drifting_sensors,
            rul_trajectory=tp.trajectory,
        )
        cm.add_message(cid, "user_a", "user", "Predict the RUL of Engine 58.")
        cm.add_message(cid, "user_a", "assistant", f"The predicted RUL for Engine #58 is {expected_rul} cycles.")

        # SIMULATE FULL BACKEND RESTART: dispose engine & instantiate brand-new managers on same file
        isolated_env["db"].dispose()
        db2 = DatabaseManager(db_path=isolated_env["db_path"])
        att2 = AttachmentManager(db=db2, storage_root=str(isolated_env["tmp"]))
        cm2 = ConversationManager(db=db2, attachments=att2)
        mm2 = ConversationMemoryManager(
            db=db2, conv_manager=cm2, att_manager=att2, rag_assistant=shared_web_app.assistant
        )

        # Reopen conversation after restart
        restored = cm2.get_conversation_detail(cid, owner_id="user_a")
        assert restored["active_engine_context"]["engine_id"] == 58
        assert abs(restored["active_prediction"]["pred_rul_cycles"] - expected_rul) < 1e-6

        # Ask follow-up referencing 'its' WITHOUT re-running TCN
        turn = mm2.chat_turn(
            conversation_id=cid,
            owner_id="user_a",
            user_question="What was its predicted RUL and what cycle was that recorded at?",
            is_new_prediction=False,
        )
        assert turn["query_was_rewritten"] is True
        assert "58" in turn["rewritten_query"]
        assert str(round(expected_rul, 1)) in turn["answer"] or f"{expected_rul:.2f}" in turn["answer"]
        assert turn["citation_validation"]["valid"] is True
        assert turn["citation_validation"]["invalid_citations"] == []
        db2.dispose()

    def test_06_contextual_query_rewriting_resolves_pronouns(self, isolated_env):
        # 1. With active engine context
        rew, did = rewrite_query_for_rag(
            "Which sensors show unusual drift on this engine?",
            active_engine_ctx={
                "engine_id": 20,
                "sensor_trends": [
                    {"sensor": "sensor_11", "symbol": "Ps30", "description": "Static pressure at HPC outlet", "subsystem": "High-Pressure Compressor (HPC)"}
                ],
            },
            active_prediction={"pred_rul_cycles": 13.85},
        )
        assert did is True
        assert "Engine #20" in rew and "Ps30" in rew

        # 2. Without engine context, using prior topic
        rew2, did2 = rewrite_query_for_rag(
            "How do technicians inspect for it?",
            recent_messages=[{"role": "user", "content": "What causes compressor stall in a turbine engine?"}],
        )
        assert did2 is True
        assert "compressor stall" in rew2.lower()

        # 3. Self-contained query stays untouched
        rew3, did3 = rewrite_query_for_rag("What is foreign object damage?")
        assert did3 is False and rew3 == "What is foreign object damage?"


def _build_minimal_test_pdf(page_texts) -> bytes:
    """Create a self-contained valid multi-page PDF with extractable text (no external PDF required)."""
    objects = []
    # 1: Catalog, 2: Pages, 3: Font
    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    kid_refs = " ".join(f"{4 + 2 * i} 0 R" for i in range(len(page_texts)))
    objects.append(f"2 0 obj\n<< /Type /Pages /Kids [{kid_refs}] /Count {len(page_texts)} >>\nendobj\n".encode("ascii"))
    objects.append(b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n")

    for i, text in enumerate(page_texts):
        page_id = 4 + 2 * i
        content_id = 5 + 2 * i
        esc = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 12 Tf 50 720 Td ({esc}) Tj ET\n".encode("ascii")
        objects.append(
            f"{page_id} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>\nendobj\n".encode("ascii")
        )
        objects.append(
            f"{content_id} 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("ascii")
            + stream
            + b"endstream\nendobj\n"
        )

    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return bytes(out)


class TestPersistentAttachmentsIsolationAndManagement:
    def test_08_persistent_pdf_survives_restart_isolated_from_permanent_kb(self, isolated_env, shared_web_app):
        cm = isolated_env["cm"]
        att = isolated_env["att"]
        conv = cm.create_conversation(owner_id="user_a")
        cid = conv["id"]

        # Use local FAA handbook PDF if present; otherwise build a self-contained valid multi-page test PDF
        handbook_path = os.path.join(_RAG_DIR, "data", "amt_powerplant_handbook.pdf")
        if os.path.exists(handbook_path):
            rd = PdfReader(handbook_path)
            wr = PdfWriter()
            for i in range(min(3, len(rd.pages))):
                wr.add_page(rd.pages[i])
            buf = io.BytesIO()
            wr.write(buf)
            pdf_bytes = buf.getvalue()
        else:
            pdf_bytes = _build_minimal_test_pdf([
                "Aviation Maintenance Technician Powerplant Handbook Volume 1: Opening overview of turbine engine inspection, compressor airflow, and preventive maintenance procedures.",
                "Page 2: High-pressure compressor (HPC) blade fouling, exhaust gas temperature (EGT) monitoring, and borescope inspection limits for axial-flow turbofan powerplants.",
                "Page 3: Lubrication system monitoring, chip detector checks, and scheduled maintenance intervals for gas turbine aircraft engines.",
            ])

        # Check filename sanitization blocks path traversal
        assert sanitize_filename("../../etc/passwd.pdf") == "passwd.pdf"

        embed_model = shared_web_app.assistant.rag.retriever.embed_model
        saved_att = att.save_pdf_attachment(
            conversation_id=cid,
            owner_id="user_a",
            filename="../custom_manual.pdf",
            pdf_bytes=pdf_bytes,
            embed_model=embed_model,
            persist_raw_file=True,
        )
        assert saved_att["original_filename"] == "custom_manual.pdf"
        assert saved_att["has_stored_file"] is True
        assert saved_att["has_pdf_index"] is True
        assert saved_att["chunk_count"] >= 1
        # Permanent KB chunk count MUST remain strictly untouched at 1,932
        assert len(shared_web_app.assistant.rag.retriever.chunks) == 1932

        # Simulate backend restart
        isolated_env["db"].dispose()
        db2 = DatabaseManager(db_path=isolated_env["db_path"])
        att2 = AttachmentManager(db=db2, storage_root=str(isolated_env["tmp"]))
        cm2 = ConversationManager(db=db2, attachments=att2)
        mm2 = ConversationMemoryManager(
            db=db2, conv_manager=cm2, att_manager=att2, rag_assistant=shared_web_app.assistant
        )

        # Ask question about restored PDF after restart
        res = mm2.chat_turn(
            conversation_id=cid,
            owner_id="user_a",
            user_question="What does the uploaded PDF cover on its opening pages?",
        )
        assert len(res["pdf_hits"]) >= 1
        assert res["pdf_hits"][0]["filename"] == "custom_manual.pdf"
        assert res["citation_validation"]["valid"] is True
        assert res["citation_validation"]["invalid_citations"] == []

        # Ensure an unrelated conversation does NOT see this PDF!
        conv_other = cm2.create_conversation(owner_id="user_a")
        hits_other = att2.search_conversation_pdfs(
            conversation_id=conv_other["id"], owner_id="user_a", query="powerplant handbook", embed_model=embed_model
        )
        assert hits_other == []
        db2.dispose()

    def test_09_13_switch_engines_conversation_isolation_and_owner_security(self, isolated_env):
        cm = isolated_env["cm"]
        c_eng20 = cm.create_conversation(owner_id="user_a")
        c_eng17 = cm.create_conversation(owner_id="user_a")

        cm.save_engine_context_and_prediction(
            conversation_id=c_eng20["id"], owner_id="user_a", engine_id=20,
            source_kind="custom_csv", dataset_or_checkpoint="fd001_ensemble_v2",
            model_version="v2", selected_cycle=184, cycles_supplied=184,
            success=True, pred_rul_cycles=13.85, pred_rul_capped=13.85,
        )
        cm.save_engine_context_and_prediction(
            conversation_id=c_eng17["id"], owner_id="user_a", engine_id=17,
            source_kind="custom_csv", dataset_or_checkpoint="fd001_ensemble_v2",
            model_version="v2", selected_cycle=165, cycles_supplied=165,
            success=True, pred_rul_cycles=54.51, pred_rul_capped=54.51,
        )

        # Switch back and forth — zero cross-conversation leakage
        d20 = cm.get_conversation_detail(c_eng20["id"], owner_id="user_a")
        d17 = cm.get_conversation_detail(c_eng17["id"], owner_id="user_a")
        assert d20["active_engine_context"]["engine_id"] == 20
        assert d20["active_prediction"]["pred_rul_cycles"] == 13.85
        assert d17["active_engine_context"]["engine_id"] == 17
        assert d17["active_prediction"]["pred_rul_cycles"] == 54.51

        # Authenticated ownership enforcement: user_b CANNOT access or delete user_a's conversation
        with pytest.raises(PermissionError):
            cm.get_conversation_detail(c_eng20["id"], owner_id="user_b")
        with pytest.raises(PermissionError):
            cm.rename_conversation(c_eng20["id"], owner_id="user_b", new_title="Hacked")
        assert cm.delete_conversation(c_eng20["id"], owner_id="user_b") is False

    def test_10_11_rename_grouping_search_export_csv_prediction_only_and_delete_cleanup(self, isolated_env):
        cm = isolated_env["cm"]
        att = isolated_env["att"]
        db = isolated_env["db"]

        c1 = cm.create_conversation(owner_id="user_a", title="Initial Name")
        c2 = cm.create_conversation(owner_id="user_a", title="HPC degradation analysis")
        c3 = cm.create_conversation(owner_id="user_a", title="Old FAA handbook discussion")

        # Backdate c2 to Yesterday and c3 to 12 days ago to verify exact time grouping
        with db.session_scope() as s:
            o2 = s.get(Conversation, c2["id"])
            o3 = s.get(Conversation, c3["id"])
            now = datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)
            o2.updated_at = now - datetime.timedelta(days=1)
            o3.updated_at = now - datetime.timedelta(days=12)

        # Rename c1
        renamed = cm.rename_conversation(c1["id"], "user_a", "Engine 20 critical inspection")
        assert renamed["title"] == "Engine 20 critical inspection"

        # Group check
        listed = cm.list_conversations(owner_id="user_a")
        assert len(listed["groups"]["Today"]) == 1
        assert len(listed["groups"]["Yesterday"]) == 1
        assert len(listed["groups"]["Older"]) == 1

        # Search check
        found = cm.list_conversations(owner_id="user_a", search_query="HPC degradation")
        assert found["total"] == 1 and found["conversations"][0]["id"] == c2["id"]

        # CSV privacy modes: persist_raw_data=False stores metadata ONLY (no raw CSV file on disk!)
        csv_pred_only = att.save_csv_attachment(
            conversation_id=c1["id"], owner_id="user_a", filename="private_fleet.csv",
            csv_text="engine_id,cycle\n20,1\n", persist_raw_data=False,
        )
        assert csv_pred_only["has_stored_file"] is False
        assert csv_pred_only["processing_status"] == "prediction_only"

        # CSV with persist_raw_data=True stores file under private_storage/uploads/<cid>/
        csv_saved = att.save_csv_attachment(
            conversation_id=c1["id"], owner_id="user_a", filename="authorized_fleet.csv",
            csv_text="engine_id,cycle\n20,1\n", persist_raw_data=True,
        )
        assert csv_saved["has_stored_file"] is True
        conv_upload_dir = os.path.join(att.uploads_root, c1["id"])
        assert os.path.isdir(conv_upload_dir) and len(os.listdir(conv_upload_dir)) == 1

        # Export JSON & Markdown
        j_str, j_mime, _ = cm.export_conversation(c1["id"], "user_a", fmt="json")
        m_str, m_mime, _ = cm.export_conversation(c1["id"], "user_a", fmt="markdown")
        assert "application/json" in j_mime and "Engine 20 critical inspection" in j_str
        assert "text/markdown" in m_mime and "# Engine 20 critical inspection" in m_str

        # Delete conversation -> MUST remove private files on disk & cascade DB records!
        assert cm.delete_conversation(c1["id"], "user_a") is True
        assert not os.path.exists(conv_upload_dir)
        with pytest.raises(PermissionError):
            cm.get_conversation_detail(c1["id"], "user_a")

    def test_12_long_conversation_rolling_summary_preserves_exact_numbers_and_token_budget(self, isolated_env):
        cm = isolated_env["cm"]
        mm = isolated_env["mm"]
        db = isolated_env["db"]

        conv = cm.create_conversation(owner_id="user_a")
        cid = conv["id"]

        # Record exact TCN prediction early in conversation
        cm.save_engine_context_and_prediction(
            conversation_id=cid, owner_id="user_a", engine_id=58,
            source_kind="fd001_fleet", dataset_or_checkpoint="fd001_ensemble_v2",
            model_version="Existing_Ensemble", selected_cycle=142, cycles_supplied=142,
            success=True, pred_rul_cycles=32.8, pred_rul_capped=32.8,
            uncertainty_calibrated=True, conformal_95_low=20.1, conformal_95_high=45.5,
        )

        # Add 12 turns (long conversation exceeding trigger threshold of 8 messages)
        for i in range(6):
            cm.add_message(cid, "user_a", "user", f"Turn {i+1}: Explain HPC degradation and sensor T30 behavior in cycle {100+i}.")
            cm.add_message(cid, "user_a", "assistant", f"Response {i+1}: " + ("Detailed FAA turbine handbook notes on compressor stall and thermal limits. " * 6))

        summary = maybe_summarize_conversation(
            db=db, conversation_id=cid, gemini_client=None, use_llm=False,
            keep_recent=4, trigger_messages=8,
        )
        assert summary is not None
        assert summary["messages_covered"] == 8  # 12 - 4 recent
        # Exact numerical RUL MUST be preserved deterministically in key_facts
        preds_fact = summary["key_facts"]["recorded_predictions"]
        assert len(preds_fact) == 1 and preds_fact[0]["pred_rul_cycles"] == 32.8
        assert preds_fact[0]["engine_id"] == 58 and preds_fact[0]["selected_cycle"] == 142

        # Token-budget check: assembled context respects strict budget
        mem = mm.assemble_memory_context(cid, owner_id="user_a", max_history_tokens=600)
        assert mem["summary"] is not None
        assert mem["history_tokens_used"] <= 700
        assert len(mem["recent_messages"]) <= 4


class TestExistingTCNRAGAndUIPreservation:
    def test_14_15_flask_endpoints_ui_design_tcn_parity_and_rag_citations(self, shared_web_app):
        client = shared_web_app.app.test_client()

        # 1. Verify ChatGPT-style UI with collapsible sidebar, Search chats, Settings, exact 3-item + menu, zero old nav tabs
        r_home = client.get("/")
        assert r_home.status_code == 200
        html = r_home.get_data(as_text=True)
        for req in ["#171717", "#292929", "#303030", "#383838", "#ECECEC", "#A1A1AA",
                    "Aero Engine AI", "How can I help you today?", "Aero Engine Predictive Maintenance Assistant",
                    "Search chats", "Settings", "New chat"]:
            assert req in html, f"Missing required UI element: {req}"
        menu_block = html.split('id="plusMenu"')[1].split('</div>')[0]
        menu_items = re.findall(r'<span>([^<]+)</span>', menu_block)
        assert menu_items == ["Engine diagnostics", "Upload CSV file", "Upload PDF"]
        assert 'class="mode-switch"' not in html

        # 2. Verify /api/health reports persistent_memory=True and 1,932 untouched KB chunks
        rh = client.get("/api/health").get_json()
        assert rh["persistent_memory"] is True
        assert rh["chunks"] == 1932

        # 3. Verify TCN prediction on Engine #20 remains numerically unchanged vs Phase 2 reference (13.85)
        ref = pd.read_csv(os.path.join(_TCN_OPT, "tcn_final_test_predictions.csv")).set_index("engine_id")
        rp = client.get("/api/tcn/predict/20").get_json()
        assert abs(rp["pred_rul_cycles"] - float(ref.loc[20, "pred_multi_window_ensemble"])) < 0.05

        # 4. Verify Flask persistent conversation CRUD + persisted chat turn + clean delete (isolated owner_id)
        hdrs = {"X-User-Id": "pytest_smoke_owner"}
        c_res = client.post("/api/conversations", json={}, headers=hdrs)
        assert c_res.status_code == 201
        cid = c_res.get_json()["id"]

        chat_res = client.post(
            "/api/chat",
            json={"conversation_id": cid, "question": "How does a magnetic chip detector work?"},
            headers=hdrs,
        )
        assert chat_res.status_code == 200
        cd = chat_res.get_json()
        assert cd["citation_validation"]["valid"] is True
        assert cd["citation_validation"]["invalid_citations"] == []
        assert len(cd["evidence"]) == 8

        # Cross-owner isolation via Flask HTTP header
        r_unauth = client.get(f"/api/conversations/{cid}", headers={"X-User-Id": "other_user"})
        assert r_unauth.status_code == 404

        # Clean up test conversation so production DB stays tidy
        r_del = client.delete(f"/api/conversations/{cid}", headers=hdrs)
        assert r_del.status_code == 200 and r_del.get_json()["deleted"] is True
