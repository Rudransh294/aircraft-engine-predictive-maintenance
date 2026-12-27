#!/opt/anaconda3/bin/python3
"""
admin_learning_ui.py — Flask Blueprint for User Feedback & Admin Learning Console
==================================================================================
Registers:
  - Minimal user-facing feedback endpoints (`/api/feedback`, `/api/feedback/conversation/<cid>`).
  - Strictly separated Administrator/Mentor review & analytics endpoints
    (`/admin/learning`, `/api/admin/learning/*`) protected by `AERO_ADMIN_TOKEN`.
"""

import os
import re
import sys
import traceback
from typing import Any, Optional

from flask import Blueprint, jsonify, render_template, request

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJ = os.path.abspath(os.path.join(_HERE, ".."))
_MEM_DIR = os.path.join(_PROJ, "conversation_memory")
for _p in (_HERE, _MEM_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from correction_memory import VerifiedCorrectionMemory
from database import DatabaseManager
from feedback_dataset_builder import AdaptiveRankingAdjuster, FeedbackDatasetBuilder
from feedback_manager import DuplicateFeedbackError, FEEDBACK_CATEGORIES, FeedbackManager
from feedback_validator import FAILURE_CLASSIFICATIONS, FeedbackValidator
from learning_analytics import LearningAnalytics
from model_version_manager import ModelVersionManager, PromotionGateError
from tcn_outcome_manager import ALLOWED_VERIFIED_DATA_SOURCES, TCNOutcomeManager


def _get_owner_id() -> str:
    raw = (request.headers.get("X-User-Id") or "local_default").strip()
    cleaned = re.sub(r"[^A-Za-z0-9_\-\.]", "", raw)[:64]
    return cleaned or "local_default"


def _get_expected_admin_token() -> str:
    return (os.getenv("AERO_ADMIN_TOKEN") or "aero-admin-dev").strip()


def _check_admin_auth() -> Optional[Any]:
    expected = _get_expected_admin_token()
    provided = (
        request.headers.get("X-Admin-Token")
        or request.args.get("token")
        or ""
    ).strip()
    if provided != expected:
        return jsonify({
            "error": "Administrator authentication required (supply valid X-Admin-Token header or ?token= parameter)."
        }), 403
    return None


def create_self_learning_blueprint(
    db: DatabaseManager,
    rag_assistant: Any,
    correction_memory: Optional[VerifiedCorrectionMemory] = None,
    tcn_outcomes: Optional[TCNOutcomeManager] = None,
) -> Blueprint:
    bp = Blueprint("self_learning", __name__)

    embed_model = getattr(rag_assistant.rag.retriever, "embed_model", None) if rag_assistant else None
    rag_iface = rag_assistant.rag if rag_assistant else None

    fb_mgr = FeedbackManager(db=db)
    corr_mem = correction_memory or VerifiedCorrectionMemory(db=db, embed_model=embed_model)
    fb_val = FeedbackValidator(db=db, correction_memory=corr_mem, rag_interface=rag_iface)
    ds_builder = FeedbackDatasetBuilder(db=db, rag_interface=rag_iface)
    adaptive = AdaptiveRankingAdjuster(dataset_builder=ds_builder, enabled=False)
    outcomes = tcn_outcomes or TCNOutcomeManager()
    versions = ModelVersionManager(db=db)
    analytics = LearningAnalytics(
        db=db,
        dataset_builder=ds_builder,
        tcn_outcomes=outcomes,
        version_manager=versions,
        adaptive_adjuster=adaptive,
    )

    # Expose components on blueprint for direct testing & web_chat access
    bp.feedback_manager = fb_mgr
    bp.correction_memory = corr_mem
    bp.feedback_validator = fb_val
    bp.dataset_builder = ds_builder
    bp.adaptive_adjuster = adaptive
    bp.tcn_outcomes = outcomes
    bp.version_manager = versions
    bp.analytics = analytics

    # ── User-Facing Feedback Endpoints (Minimal, Owner-Scoped) ───────────────

    @bp.route("/api/feedback", methods=["POST"])
    def submit_feedback_api():
        owner_id = _get_owner_id()
        data = request.get_json(silent=True) or {}
        try:
            rec = fb_mgr.submit_feedback(
                owner_id=owner_id,
                rating=data.get("rating"),
                conversation_id=data.get("conversation_id"),
                message_id=data.get("message_id"),
                category=data.get("category"),
                user_correction=data.get("user_correction"),
                supporting_evidence=data.get("supporting_evidence"),
                original_query=data.get("original_query"),
                generated_answer=data.get("generated_answer"),
                retrieval_trace=data.get("retrieval_trace"),
                source_citations=data.get("source_citations"),
                model_version=data.get("model_version"),
                rag_config_version=data.get("rag_config_version"),
                tcn_checkpoint_version=data.get("tcn_checkpoint_version"),
            )
            return jsonify({"saved": True, "feedback": rec}), 201
        except DuplicateFeedbackError as exc:
            return jsonify({"error": str(exc)}), 409
        except PermissionError as exc:
            return jsonify({"error": str(exc)}), 404
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except Exception as exc:
            traceback.print_exc()
            return jsonify({"error": str(exc)}), 500

    @bp.route("/api/feedback/conversation/<conversation_id>", methods=["GET"])
    def feedback_for_conversation_api(conversation_id: str):
        owner_id = _get_owner_id()
        return jsonify({
            "conversation_id": conversation_id,
            "by_message": fb_mgr.get_feedback_by_conversation(conversation_id, owner_id=owner_id),
        })

    # ── Separate Administrator Learning Dashboard UI ─────────────────────────

    @bp.route("/admin/learning", methods=["GET"])
    def admin_learning_page():
        return render_template(
            "admin_learning.html",
            feedback_categories=FEEDBACK_CATEGORIES,
            failure_classifications=FAILURE_CLASSIFICATIONS,
            verified_data_sources=sorted(ALLOWED_VERIFIED_DATA_SOURCES),
        )

    # ── Administrator-Only Learning APIs ─────────────────────────────────────

    @bp.route("/api/admin/learning/analytics", methods=["GET"])
    def admin_analytics_api():
        auth_err = _check_admin_auth()
        if auth_err is not None:
            return auth_err
        return jsonify(analytics.get_dashboard_summary())

    @bp.route("/api/admin/learning/feedback", methods=["GET"])
    def admin_list_feedback_api():
        auth_err = _check_admin_auth()
        if auth_err is not None:
            return auth_err
        status = request.args.get("status", default=None)
        rating = request.args.get("rating", default=None)
        return jsonify({
            "feedback": fb_mgr.list_feedback(status=status, rating=rating, limit=150),
            "categories": FEEDBACK_CATEGORIES,
            "failure_classifications": FAILURE_CLASSIFICATIONS,
        })

    @bp.route("/api/admin/learning/feedback/<feedback_id>/analyze", methods=["POST"])
    def admin_analyze_feedback_api(feedback_id: str):
        auth_err = _check_admin_auth()
        if auth_err is not None:
            return auth_err
        try:
            diag = fb_val.analyze_feedback_against_sources(feedback_id)
            return jsonify(diag)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 404

    @bp.route("/api/admin/learning/feedback/<feedback_id>/review", methods=["POST"])
    def admin_review_feedback_api(feedback_id: str):
        auth_err = _check_admin_auth()
        if auth_err is not None:
            return auth_err
        data = request.get_json(silent=True) or {}
        try:
            out = fb_val.review_feedback(
                feedback_id=feedback_id,
                decision=data.get("decision"),
                reviewer_id=data.get("reviewer_id") or "admin_mentor",
                failure_classification=data.get("failure_classification"),
                reviewer_notes=data.get("reviewer_notes"),
                edited_corrected_answer=data.get("edited_corrected_answer"),
                supporting_chunk_ids=data.get("supporting_chunk_ids"),
                external_approved_source=data.get("external_approved_source"),
                add_to_correction_memory=bool(data.get("add_to_correction_memory", True)),
                embed_model=embed_model,
            )
            return jsonify(out)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except Exception as exc:
            traceback.print_exc()
            return jsonify({"error": str(exc)}), 500

    @bp.route("/api/admin/learning/corrections", methods=["GET"])
    def admin_list_corrections_api():
        auth_err = _check_admin_auth()
        if auth_err is not None:
            return auth_err
        return jsonify({"corrections": corr_mem.list_corrections(active_only=False)})

    @bp.route("/api/admin/learning/corrections/<correction_id>/revoke", methods=["POST"])
    def admin_revoke_correction_api(correction_id: str):
        auth_err = _check_admin_auth()
        if auth_err is not None:
            return auth_err
        data = request.get_json(silent=True) or {}
        res = corr_mem.revoke_correction(
            correction_id=correction_id,
            reviewer_id=data.get("reviewer_id") or "admin_mentor",
            reason=data.get("reason") or "Revoked by administrator",
            embed_model=embed_model,
        )
        if res is None:
            return jsonify({"error": "Correction not found."}), 404
        return jsonify(res)

    @bp.route("/api/admin/learning/triplets", methods=["GET"])
    def admin_triplets_api():
        auth_err = _check_admin_auth()
        if auth_err is not None:
            return auth_err
        triplets = ds_builder.build_reranker_triplets()
        return jsonify({
            "count": len(triplets),
            "adaptive_ranking_enabled": adaptive.enabled,
            "triplets": triplets,
        })

    @bp.route("/api/admin/learning/tcn-outcomes", methods=["GET"])
    def admin_list_outcomes_api():
        auth_err = _check_admin_auth()
        if auth_err is not None:
            return auth_err
        return jsonify({
            "outcomes": outcomes.list_outcomes(limit=200),
            "manifest_summary": outcomes.export_offline_training_manifest(),
        })

    @bp.route("/api/admin/learning/tcn-outcomes", methods=["POST"])
    def admin_record_outcome_api():
        auth_err = _check_admin_auth()
        if auth_err is not None:
            return auth_err
        data = request.get_json(silent=True) or {}
        try:
            rec = outcomes.record_prediction_outcome(
                engine_id=str(data["engine_id"]),
                sensor_data_ref=str(data.get("sensor_data_ref") or "manual_ref"),
                tcn_checkpoint_version=str(data.get("tcn_checkpoint_version") or "fd001_ensemble_v2"),
                prediction_cycle=int(data["prediction_cycle"]),
                predicted_rul=float(data["predicted_rul"]),
                data_source=str(data.get("data_source") or "uploaded_csv_unverified"),
                operating_conditions=data.get("operating_conditions"),
            )
            return jsonify(rec), 201
        except (KeyError, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400

    @bp.route("/api/admin/learning/tcn-outcomes/<outcome_id>/verify", methods=["POST"])
    def admin_verify_outcome_api(outcome_id: str):
        auth_err = _check_admin_auth()
        if auth_err is not None:
            return auth_err
        data = request.get_json(silent=True) or {}
        try:
            rec = outcomes.verify_outcome_label(
                outcome_id=outcome_id,
                verified_actual_rul=float(data["verified_actual_rul"]),
                eol_definition=str(data.get("eol_definition") or ""),
                data_source=str(data.get("data_source") or ""),
                verifier_id=str(data.get("verifier_id") or "admin_mentor"),
                verification_notes=data.get("verification_notes"),
                label_origin=str(data.get("label_origin") or "independent_ground_truth"),
            )
            return jsonify(rec)
        except (KeyError, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400

    @bp.route("/api/admin/learning/versions", methods=["GET"])
    def admin_list_versions_api():
        auth_err = _check_admin_auth()
        if auth_err is not None:
            return auth_err
        return jsonify({
            "versions": versions.list_versions(),
            "evaluations": versions.list_evaluations(),
        })

    @bp.route("/api/admin/learning/versions", methods=["POST"])
    def admin_register_version_api():
        auth_err = _check_admin_auth()
        if auth_err is not None:
            return auth_err
        data = request.get_json(silent=True) or {}
        try:
            rec = versions.register_candidate(
                component=str(data["component"]),
                version_tag=str(data["version_tag"]),
                description=str(data.get("description") or ""),
                config=data.get("config"),
            )
            return jsonify(rec), 201
        except (KeyError, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400

    @bp.route("/api/admin/learning/evaluations", methods=["POST"])
    def admin_record_eval_api():
        auth_err = _check_admin_auth()
        if auth_err is not None:
            return auth_err
        data = request.get_json(silent=True) or {}
        try:
            rec = versions.record_evaluation(
                version_id=str(data["version_id"]),
                dataset_name=str(data["dataset_name"]),
                metrics=data.get("metrics") or {},
                passed_gate=bool(data.get("passed_gate", False)),
                evaluator_id=str(data.get("evaluator_id") or "admin_mentor"),
                baseline_comparison=data.get("baseline_comparison"),
                notes=data.get("notes"),
            )
            return jsonify(rec), 201
        except (KeyError, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400

    @bp.route("/api/admin/learning/versions/<version_id>/promote", methods=["POST"])
    def admin_promote_version_api(version_id: str):
        auth_err = _check_admin_auth()
        if auth_err is not None:
            return auth_err
        data = request.get_json(silent=True) or {}
        try:
            rec = versions.promote_version(
                version_id=version_id,
                reviewer_id=str(data.get("reviewer_id") or "admin_mentor"),
            )
            return jsonify(rec)
        except PromotionGateError as exc:
            return jsonify({"error": str(exc)}), 422
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

    @bp.route("/api/admin/learning/versions/<component>/rollback", methods=["POST"])
    def admin_rollback_api(component: str):
        auth_err = _check_admin_auth()
        if auth_err is not None:
            return auth_err
        data = request.get_json(silent=True) or {}
        try:
            rec = versions.rollback_to_baseline(
                component=component,
                reviewer_id=str(data.get("reviewer_id") or "admin_mentor"),
            )
            return jsonify(rec)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

    return bp
