#!/opt/anaconda3/bin/python3
"""
custom_engine_ui.py — Flask Blueprint for Custom Engine RUL Prediction & Session RAG
=====================================================================================
Registers `/api/custom/*` endpoints onto the existing Aero Engine Flask web app
(`rag_improved/web_chat.py`) while sharing the already-loaded Configuration A RAG
assistant (zero duplicate BGE/FAISS/BM25/MiniLM memory).

Endpoints:
  - GET    /api/custom/spec            : Model checkpoints, required 17 features, units, OOD thresholds
  - GET    /api/custom/template.csv    : Downloadable CSV input template
  - GET    /api/custom/sample.csv      : Downloadable genuine C-MAPSS FD001 simulated example CSV
  - GET    /api/custom/sample-rows     : First N rows of simulated example for Manual Entry demo
  - POST   /api/custom/inspect-csv     : Preview uploaded CSV, detect engines/cycles, suggest sensor mapping
  - POST   /api/custom/validate        : Validate CSV or manual rows without running inference
  - POST   /api/custom/predict         : Run validated 10-step TCN inference & store in session context
  - GET    /api/custom/session         : List session engines, active record, and prediction history
  - POST   /api/custom/session/select  : Switch active custom engine in session
  - DELETE /api/custom/session         : Clear single engine (`?record_id=...`) or entire session
  - POST   /api/custom/chat            : Sync grounded RAG follow-up question for active custom engine
  - POST   /api/custom/chat/stream     : Streaming SSE grounded RAG follow-up for active custom engine
"""

import io
import json
import os
import sys
import traceback
from typing import Any, Dict, List, Optional, Tuple

from flask import Blueprint, Response, jsonify, request, send_file, stream_with_context
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from custom_engine_inference import (
    SAMPLE_CSV_PATH,
    TEMPLATE_CSV_PATH,
    CustomEngineInferencePipeline,
    generate_template_and_sample_csvs,
)
from engine_context_manager import CustomEngineRAGChat, EngineSessionManager
from sensor_mapping import (
    TEMPLATE_ORDERED_COLS,
    suggest_column_mapping,
)


def _parse_csv_text(csv_text: str) -> pd.DataFrame:
    """Parse CSV text cleanly, ignoring leading `#` instruction/comment lines."""
    if not csv_text or not csv_text.strip():
        return pd.DataFrame()
    return pd.read_csv(io.StringIO(csv_text), comment="#")


def _extract_dataframe_from_payload(data: Dict[str, Any]) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """
    Accept either:
      - `csv_text`: raw CSV string (from Method A CSV upload)
      - `rows`: list of dicts (from Method B Manual data entry table)
    Returns `(df_or_None, error_message_or_None)`.
    """
    if "rows" in data and data["rows"] is not None:
        rows = data["rows"]
        if not isinstance(rows, list):
            return None, "'rows' must be a list of cycle objects."
        if len(rows) == 0:
            return pd.DataFrame(), None
        return pd.DataFrame(rows), None

    if "csv_text" in data and data["csv_text"] is not None:
        try:
            df = _parse_csv_text(str(data["csv_text"]))
            return df, None
        except Exception as exc:
            return None, f"Failed to parse CSV content: {exc}"

    return None, None


def create_custom_engine_blueprint(
    rag_assistant: Any,
    inference_pipeline: Optional[CustomEngineInferencePipeline] = None,
    session_manager: Optional[EngineSessionManager] = None,
    conv_manager: Any = None,
    att_manager: Any = None,
) -> Blueprint:
    """
    Create and configure the Flask Blueprint for Custom Engine RUL Prediction.
    Optionally integrates with `ConversationManager` & `AttachmentManager` for
    persistent SQLite storage of uploaded CSVs, engine contexts, and predictions.
    """
    bp = Blueprint("custom_engine", __name__, url_prefix="/api/custom")

    # Ensure downloadable template & sample CSVs exist
    if not os.path.exists(TEMPLATE_CSV_PATH) or not os.path.exists(SAMPLE_CSV_PATH):
        generate_template_and_sample_csvs()

    inf_pipe = inference_pipeline or CustomEngineInferencePipeline()
    sess_mgr = session_manager or EngineSessionManager()
    rag_chat = CustomEngineRAGChat(rag_assistant=rag_assistant, session_manager=sess_mgr)

    # Expose internals on blueprint for testing/inspection
    bp.inference_pipeline = inf_pipe
    bp.session_manager = sess_mgr
    bp.rag_chat = rag_chat
    bp.conv_manager = conv_manager
    bp.att_manager = att_manager

    @bp.route("/spec", methods=["GET"])
    def spec():
        return jsonify(inf_pipe.get_model_specification())

    @bp.route("/template.csv", methods=["GET"])
    def download_template():
        if not os.path.exists(TEMPLATE_CSV_PATH):
            generate_template_and_sample_csvs()
        return send_file(
            TEMPLATE_CSV_PATH,
            mimetype="text/csv",
            as_attachment=True,
            download_name="engine_input_template.csv",
        )

    @bp.route("/sample.csv", methods=["GET"])
    def download_sample():
        if not os.path.exists(SAMPLE_CSV_PATH):
            generate_template_and_sample_csvs()
        return send_file(
            SAMPLE_CSV_PATH,
            mimetype="text/csv",
            as_attachment=True,
            download_name="sample_engine_input.csv",
        )

    @bp.route("/sample-rows", methods=["GET"])
    def sample_rows():
        """Return genuine simulated C-MAPSS FD001 rows for Method B manual-table demo."""
        engine_id = request.args.get("engine_id", default=20, type=int)
        n_rows = max(1, min(184, request.args.get("n", default=35, type=int)))
        if not os.path.exists(SAMPLE_CSV_PATH):
            generate_template_and_sample_csvs()
        df = pd.read_csv(SAMPLE_CSV_PATH, comment="#")
        sub = df[df["engine_id"] == engine_id].sort_values("cycle")
        if sub.empty:
            sub = df.sort_values(["engine_id", "cycle"])
        # Take the last n_rows so the sequence reflects active degradation while staying compact
        sub = sub.tail(n_rows).reset_index(drop=True)
        # Re-index cycle 1..n_rows only if user explicitly asked for compact demo? No! Keep genuine cycles!
        return jsonify({
            "source_notice": "SIMULATED EXAMPLE DATA ONLY — NASA C-MAPSS test_FD001 (NOT real-world engine measurements).",
            "engine_id": int(sub["engine_id"].iloc[0]),
            "n_rows": len(sub),
            "columns": TEMPLATE_ORDERED_COLS,
            "rows": sub[TEMPLATE_ORDERED_COLS].to_dict(orient="records"),
        })

    @bp.route("/inspect-csv", methods=["POST"])
    def inspect_csv():
        """
        Inspect an uploaded CSV (multipart `file` or JSON `csv_text`):
        returns preview rows, detected engine IDs & cycle ranges, and suggested
        sensor mappings (flagging ambiguous custom names that need confirmation).
        """
        try:
            if "file" in request.files:
                raw_bytes = request.files["file"].read()
                csv_text = raw_bytes.decode("utf-8", errors="replace")
                filename = request.files["file"].filename or "uploaded.csv"
            else:
                data = request.get_json(silent=True) or {}
                csv_text = str(data.get("csv_text") or "")
                filename = str(data.get("filename") or "uploaded.csv")

            if not csv_text.strip():
                return jsonify({"error": "Uploaded CSV file is empty."}), 400

            df = _parse_csv_text(csv_text)
            if df.empty:
                return jsonify({"error": "CSV contains headers only and zero data rows."}), 400

            mapping_info = suggest_column_mapping(list(df.columns))
            sugg_by_tgt = {s["target_feature"]: s for s in mapping_info["suggestions"]}

            # Detect engines & cycle bounds if engine_id / cycle columns were found
            eid_col = sugg_by_tgt["engine_id"]["matched_column"]
            cyc_col = sugg_by_tgt["cycle"]["matched_column"]
            engines_summary: List[Dict[str, Any]] = []
            if eid_col and eid_col in df.columns:
                eids_num = pd.to_numeric(df[eid_col], errors="coerce").dropna().astype(int)
                for eid in sorted(eids_num.unique().tolist()):
                    sub = df[pd.to_numeric(df[eid_col], errors="coerce") == eid]
                    c_min, c_max = None, None
                    if cyc_col and cyc_col in sub.columns:
                        c_s = pd.to_numeric(sub[cyc_col], errors="coerce").dropna()
                        if len(c_s) > 0:
                            c_min, c_max = int(c_s.min()), int(c_s.max())
                    engines_summary.append({
                        "engine_id": int(eid),
                        "row_count": int(len(sub)),
                        "min_cycle": c_min,
                        "max_cycle": c_max,
                    })
            else:
                c_min, c_max = None, None
                if cyc_col and cyc_col in df.columns:
                    c_s = pd.to_numeric(df[cyc_col], errors="coerce").dropna()
                    if len(c_s) > 0:
                        c_min, c_max = int(c_s.min()), int(c_s.max())
                engines_summary.append({
                    "engine_id": 1,
                    "row_count": int(len(df)),
                    "min_cycle": c_min,
                    "max_cycle": c_max,
                    "inferred_single_engine": True,
                })

            preview_df = df.head(8).where(pd.notnull(df.head(8)), None)
            return jsonify({
                "filename": filename,
                "total_rows": int(len(df)),
                "total_columns": int(len(df.columns)),
                "columns": list(df.columns),
                "preview_rows": preview_df.to_dict(orient="records"),
                "engines": engines_summary,
                "mapping_suggestion": mapping_info,
            })
        except Exception as exc:
            traceback.print_exc()
            return jsonify({"error": f"CSV inspection failed: {exc}"}), 400

    @bp.route("/validate", methods=["POST"])
    def validate_only():
        data = request.get_json(silent=True) or {}
        df_raw, parse_err = _extract_dataframe_from_payload(data)
        if parse_err:
            return jsonify({"error": parse_err}), 400

        ckpt_id = str(data.get("checkpoint_id") or "fd001_ensemble_v2")
        ckpt_meta = inf_pipe.get_model_specification()["checkpoints"].get(ckpt_id)
        if not ckpt_meta:
            return jsonify({"error": f"Unknown checkpoint_id '{ckpt_id}'."}), 400

        sel_eid = data.get("engine_id")
        sel_eid = int(sel_eid) if sel_eid not in (None, "") else None
        sel_cyc = data.get("cycle")
        sel_cyc = int(sel_cyc) if sel_cyc not in (None, "") else None

        _, report = inf_pipe.validator.validate(
            df_raw=df_raw,
            column_mapping=data.get("column_mapping"),
            unit_overrides=data.get("unit_overrides"),
            confirmed_ambiguous=data.get("confirmed_ambiguous"),
            selected_engine_id=sel_eid,
            selected_cycle=sel_cyc,
            min_cycles=int(ckpt_meta["min_cycles"]),
            full_window_size=int(ckpt_meta["full_window_size"]),
        )
        return jsonify(report.to_dict())

    @bp.route("/predict", methods=["POST"])
    def predict():
        data = request.get_json(silent=True) or {}
        session_id = str(data.get("session_id") or "default").strip() or "default"
        df_raw, parse_err = _extract_dataframe_from_payload(data)
        if parse_err:
            return jsonify({"error": parse_err}), 400

        ckpt_id = str(data.get("checkpoint_id") or "fd001_ensemble_v2")
        sel_eid = data.get("engine_id")
        sel_eid = int(sel_eid) if sel_eid not in (None, "") else None
        sel_cyc = data.get("cycle")
        sel_cyc = int(sel_cyc) if sel_cyc not in (None, "") else None

        try:
            res = inf_pipe.predict(
                df_raw=df_raw,
                checkpoint_id=ckpt_id,
                column_mapping=data.get("column_mapping"),
                unit_overrides=data.get("unit_overrides"),
                confirmed_ambiguous=data.get("confirmed_ambiguous"),
                selected_engine_id=sel_eid,
                selected_cycle=sel_cyc,
                credentials=data.get("credentials"),
            )
            res_dict = res.to_dict()
            # Store in session (even withheld OOD results, so user can ask follow-up questions about WHY!)
            rec = None
            if df_raw is not None and len(df_raw) > 0:
                rec = sess_mgr.store_result(session_id, res_dict)

            # Optional persistent SQLite storage bound to conversation_id
            persisted_conv_id = None
            persisted_att = None
            persisted_ctx = None
            persisted_pred = None
            conv_id_req = data.get("conversation_id")
            if conv_manager is not None and (conv_id_req or data.get("persist_to_conversation")):
                owner_id = (request.headers.get("X-User-Id") or "local_default").strip()[:64] or "local_default"
                conv_obj = conv_manager.ensure_conversation(conv_id_req, owner_id=owner_id)
                persisted_conv_id = conv_obj["id"]

                # Optionally save CSV file or prediction-only metadata
                persist_raw_csv = bool(data.get("persist_raw_csv", True))
                if att_manager is not None and data.get("csv_text"):
                    persisted_att = att_manager.save_csv_attachment(
                        conversation_id=persisted_conv_id,
                        owner_id=owner_id,
                        filename=str(data.get("filename") or "custom_engine.csv"),
                        csv_text=str(data.get("csv_text")),
                        persist_raw_data=persist_raw_csv,
                        extra_metadata={
                            "checkpoint_id": ckpt_id,
                            "selected_engine_id": res_dict["validation"].get("selected_engine_id"),
                            "selected_cycle": res_dict["validation"].get("selected_prediction_cycle"),
                        },
                    )

                pred_p = res_dict.get("prediction") or {}
                unc_p = pred_p.get("uncertainty") or {}
                val_p = dict(res_dict.get("validation") or {})
                if res_dict.get("model_attribution") is not None:
                    val_p["model_attribution"] = res_dict["model_attribution"]
                if pred_p.get("ensemble_aggregation") is not None:
                    val_p["ensemble_aggregation"] = pred_p["ensemble_aggregation"]
                if pred_p.get("early_cycle_policy") is not None:
                    val_p["early_cycle_policy"] = pred_p["early_cycle_policy"]
                eid_saved = pred_p.get("engine_id") or val_p.get("selected_engine_id") or sel_eid or 1
                persisted_ctx, persisted_pred = conv_manager.save_engine_context_and_prediction(
                    conversation_id=persisted_conv_id,
                    owner_id=owner_id,
                    engine_id=int(eid_saved),
                    source_kind="custom_csv" if data.get("csv_text") else "manual_entry",
                    dataset_or_checkpoint=ckpt_id,
                    model_version=str(res_dict["checkpoint_info"].get("display_name", ckpt_id)),
                    selected_cycle=pred_p.get("current_cycle") or val_p.get("selected_prediction_cycle"),
                    cycles_supplied=int(pred_p.get("cycles_supplied") or val_p.get("cycles_supplied") or 0),
                    success=bool(res.success),
                    pred_rul_cycles=pred_p.get("pred_rul_cycles"),
                    pred_rul_capped=pred_p.get("pred_rul_capped"),
                    rul_unit=str(pred_p.get("rul_unit") or "operating cycles"),
                    uncertainty_calibrated=bool(unc_p.get("calibrated", False)),
                    mc_std=unc_p.get("mc_std"),
                    conformal_90_low=unc_p.get("conformal_90_low"),
                    conformal_90_high=unc_p.get("conformal_90_high"),
                    conformal_95_low=unc_p.get("conformal_95_low"),
                    conformal_95_high=unc_p.get("conformal_95_high"),
                    risk_level=pred_p.get("risk_level"),
                    degradation_slope=pred_p.get("degradation_slope_per_cycle"),
                    member_predictions=pred_p.get("member_predictions"),
                    rul_trajectory=res_dict.get("rul_trajectory"),
                    rul_changes=res_dict.get("rul_changes"),
                    sensor_histories=res_dict.get("sensor_histories"),
                    credentials=res_dict.get("credentials"),
                    validation=val_p,
                    distribution=val_p.get("distribution_assessment"),
                    sensor_trends=res_dict.get("sensor_trends"),
                    limitations=res_dict.get("limitations"),
                    attachment_id=persisted_att["id"] if persisted_att else None,
                )

            payload = {
                **res_dict,
                "session_id": session_id,
                "record_id": rec.record_id if rec else None,
                "prediction_history": rec.prediction_history if rec else [],
                "session": sess_mgr.get_session_summary(session_id),
                "conversation_id": persisted_conv_id,
                "persisted_attachment": persisted_att,
                "engine_context_id": persisted_ctx["id"] if persisted_ctx else None,
                "prediction_id": persisted_pred["id"] if persisted_pred else None,
            }
            return jsonify(payload), (200 if res.success else 422)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except Exception as exc:
            traceback.print_exc()
            return jsonify({"error": str(exc)}), 500

    @bp.route("/session", methods=["GET"])
    def get_session():
        session_id = request.args.get("session_id", default="default")
        summary = sess_mgr.get_session_summary(session_id)
        active = sess_mgr.get_active_record(session_id)
        summary["active_result"] = active.latest_result if active else None
        summary["active_history"] = active.prediction_history if active else []
        return jsonify(summary)

    @bp.route("/session/select", methods=["POST"])
    def select_engine():
        data = request.get_json(silent=True) or {}
        session_id = str(data.get("session_id") or "default")
        record_id = str(data.get("record_id") or "")
        rec = sess_mgr.select_active(session_id, record_id)
        if rec is None:
            return jsonify({"error": f"Engine record '{record_id}' not found in session."}), 404
        summary = sess_mgr.get_session_summary(session_id)
        summary["active_result"] = rec.latest_result
        summary["active_history"] = rec.prediction_history
        return jsonify(summary)

    @bp.route("/session", methods=["DELETE"])
    def clear_session():
        session_id = request.args.get("session_id", default="default")
        record_id = request.args.get("record_id", default=None)
        if record_id:
            sess_mgr.remove_engine(session_id, record_id)
        else:
            sess_mgr.clear_session(session_id)
        return jsonify(sess_mgr.get_session_summary(session_id))

    @bp.route("/chat", methods=["POST"])
    def custom_chat():
        data = request.get_json(silent=True) or {}
        session_id = str(data.get("session_id") or "default")
        question = (data.get("question") or "").strip()
        record_id = data.get("record_id") or None
        top_k = max(1, min(10, int(data.get("top_k", 8))))
        if not question:
            return jsonify({"error": "Please enter a follow-up question."}), 400
        try:
            out = rag_chat.answer_followup(
                session_id=session_id,
                question=question,
                record_id=record_id,
                top_k=top_k,
            )
            return jsonify(out)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except Exception as exc:
            traceback.print_exc()
            return jsonify({"error": str(exc)}), 500

    @bp.route("/chat/stream", methods=["POST"])
    def custom_chat_stream():
        data = request.get_json(silent=True) or {}
        session_id = str(data.get("session_id") or "default")
        question = (data.get("question") or "").strip()
        record_id = data.get("record_id") or None
        top_k = max(1, min(10, int(data.get("top_k", 8))))
        if not question:
            return jsonify({"error": "Please enter a follow-up question."}), 400

        def event_stream():
            try:
                for evt in rag_chat.stream_answer_followup(
                    session_id=session_id,
                    question=question,
                    record_id=record_id,
                    top_k=top_k,
                ):
                    yield f"data: {json.dumps(evt)}\n\n"
            except Exception as exc:
                traceback.print_exc()
                yield f"data: {json.dumps({'type': 'error', 'error': str(exc)})}\n\n"

        return Response(
            stream_with_context(event_stream()),
            mimetype="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return bp
