#!/opt/anaconda3/bin/python3
"""
learning_analytics.py — Administrator Learning Analytics Aggregator (Task 7)
============================================================================
Computes read-only analytics for the separate administrator learning dashboard:
  - Total feedback received, thumbs-up vs thumbs-down counts
  - Verified, pending, and rejected corrections
  - Common retrieval failures & common answer failures (by failure class & category)
  - Available verified reranker `(query, pos, neg)` training triplets
  - Available verified TCN labelled trajectories
  - Model versions & independent evaluation history
"""

import os
import sys
from collections import Counter
from typing import Any, Dict

from sqlalchemy import select

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJ = os.path.abspath(os.path.join(_HERE, ".."))
_MEM_DIR = os.path.join(_PROJ, "conversation_memory")
for _p in (_HERE, _MEM_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from conversation_models import FeedbackRecord, VerifiedCorrection
from database import DatabaseManager
from feedback_dataset_builder import AdaptiveRankingAdjuster, FeedbackDatasetBuilder
from model_version_manager import ModelVersionManager
from tcn_outcome_manager import TCNOutcomeManager


class LearningAnalytics:
    """Aggregates administrator-only self-improving system telemetry."""

    def __init__(
        self,
        db: DatabaseManager,
        dataset_builder: FeedbackDatasetBuilder,
        tcn_outcomes: TCNOutcomeManager,
        version_manager: ModelVersionManager,
        adaptive_adjuster: AdaptiveRankingAdjuster,
    ):
        self.db = db
        self.dataset_builder = dataset_builder
        self.tcn_outcomes = tcn_outcomes
        self.versions = version_manager
        self.adaptive = adaptive_adjuster

    def get_dashboard_summary(self) -> Dict[str, Any]:
        with self.db.session_scope() as session:
            fbs = list(session.scalars(select(FeedbackRecord)).all())
            corrs = list(session.scalars(select(VerifiedCorrection)).all())

        total_fb = len(fbs)
        pos_fb = sum(1 for f in fbs if f.rating == "up")
        neg_fb = sum(1 for f in fbs if f.rating == "down")
        pending_fb = sum(1 for f in fbs if f.verification_status == "pending")
        approved_fb = sum(1 for f in fbs if f.verification_status == "approved")
        rejected_fb = sum(1 for f in fbs if f.verification_status == "rejected")
        poisoned_flagged = sum(
            1 for f in fbs if f.poisoning_flags_json and f.poisoning_flags_json not in ("[]", "null", "")
        )

        verified_corrs_active = sum(
            1 for c in corrs if c.verification_status == "approved" and c.is_active
        )
        revoked_corrs = sum(1 for c in corrs if c.verification_status == "revoked" or not c.is_active)

        cat_counts = Counter(f.category for f in fbs if f.category)
        fail_counts = Counter(f.failure_classification for f in fbs if f.failure_classification)

        retrieval_failures = {
            "retrieval_failure": fail_counts.get("retrieval_failure", 0),
            "ranking_failure": fail_counts.get("ranking_failure", 0),
            "missing_knowledge": fail_counts.get("missing_knowledge", 0),
        }
        answer_failures = {
            "llm_generation_failure": fail_counts.get("llm_generation_failure", 0),
            "citation_failure": fail_counts.get("citation_failure", 0),
            "tcn_prediction_error": fail_counts.get("tcn_prediction_error", 0),
            "incorrect_user_feedback": fail_counts.get("incorrect_user_feedback", 0),
        }

        triplets = self.dataset_builder.build_reranker_triplets()
        tcn_manifest = self.tcn_outcomes.export_offline_training_manifest()
        all_outcomes = self.tcn_outcomes.list_outcomes(limit=500)

        return {
            "feedback_totals": {
                "total": total_fb,
                "positive": pos_fb,
                "negative": neg_fb,
                "pending_review": pending_fb,
                "approved_feedback": approved_fb,
                "rejected_feedback": rejected_fb,
                "poisoning_flagged": poisoned_flagged,
            },
            "correction_memory": {
                "verified_active": verified_corrs_active,
                "revoked_or_superseded": revoked_corrs,
                "total_records": len(corrs),
            },
            "feedback_categories": dict(cat_counts),
            "failure_classifications": dict(fail_counts),
            "common_retrieval_failures": retrieval_failures,
            "common_answer_failures": answer_failures,
            "adaptive_retrieval": {
                "available_reranker_triplets": len(triplets),
                "experimental_adaptive_ranking_enabled": bool(self.adaptive.enabled),
                "automatic_cross_encoder_retraining": False,
            },
            "tcn_learning_readiness": {
                "total_recorded_outcomes": len(all_outcomes),
                "verified_labelled_trajectories": tcn_manifest["verified_trajectories_count"],
                "unverified_outcomes": sum(1 for o in all_outcomes if o["verification_status"] == "unverified"),
                "verified_mean_abs_error": tcn_manifest["verified_mean_abs_error"],
                "ready_for_controlled_offline_finetuning": tcn_manifest["ready_for_controlled_offline_finetuning"],
                "automatic_tcn_retraining": False,
            },
            "model_versions": self.versions.list_versions(),
            "evaluation_history": self.versions.list_evaluations(limit=30),
        }
