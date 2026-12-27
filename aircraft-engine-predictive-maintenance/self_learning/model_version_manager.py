#!/opt/anaconda3/bin/python3
"""
model_version_manager.py — Versioned Models, Independent Evaluation Gate & Rollback
====================================================================================
Task 8 — Evaluation & Safety:
  - Seeds and preserves all frozen baseline versions (`rag_config`, `reranker`,
    `adaptive_ranking`, `tcn_checkpoint`).
  - Registers candidate versions cleanly without replacing baselines.
  - Requires at least one independent `EvaluationHistoryRecord` with
    `passed_gate == True` BEFORE promoting any candidate version.
  - Supports instant audited rollback to baseline or any previously validated version.
"""

import json
import os
import sys
from typing import Any, Dict, List, Optional

from sqlalchemy import desc, select

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJ = os.path.abspath(os.path.join(_HERE, ".."))
_MEM_DIR = os.path.join(_PROJ, "conversation_memory")
for _p in (_HERE, _MEM_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from conversation_models import EvaluationHistoryRecord, ModelVersionRecord, _utcnow
from database import DatabaseManager

VALID_COMPONENTS = {"rag_config", "reranker", "adaptive_ranking", "tcn_checkpoint"}

DEFAULT_BASELINES = [
    {
        "component": "rag_config",
        "version_tag": "v2_combined_config_A_1932",
        "description": "Approved Configuration A baseline: 1,932 FAA+PDM chunks, BGE-base, FAISS 60, BM25 60, RRF 20 (k=60, 0.5/0.5), MiniLM Top 8, Gemini 3.5 Flash-Lite, deterministic E1..E8 citations.",
        "config": {"faiss_k": 60, "bm25_k": 60, "rrf_k": 60, "rrf_top_k": 20, "final_top_k": 8, "enable_query_decomposition": False},
    },
    {
        "component": "reranker",
        "version_tag": "ms-marco-MiniLM-L-6-v2-baseline",
        "description": "Frozen MiniLM cross-encoder reranker baseline (unretrained).",
        "config": {"model": "cross-encoder/ms-marco-MiniLM-L-6-v2"},
    },
    {
        "component": "adaptive_ranking",
        "version_tag": "adaptive_ranking_v0_disabled",
        "description": "Baseline: experimental feedback-based ranking adjustment DISABLED by default.",
        "config": {"enabled": False},
    },
    {
        "component": "tcn_checkpoint",
        "version_tag": "fd001_ensemble_v2",
        "description": "Retained Phase 2 Multi-Window TCN Ensemble baseline (TCN-40 [0.3458] + TCN-60 [0.6542], ema_10, calibrated 95% conformal intervals; FD001 capped RMSE 13.621).",
        "config": {"weights": {"TCN_40": 0.3458, "TCN_60": 0.6542}, "feature_mode": "ema_10", "rul_cap": 125},
    },
]


class PromotionGateError(ValueError):
    """Raised when attempting to promote a candidate version without a passing independent evaluation."""


class ModelVersionManager:
    """Manages versioned components, independent evaluations, gated promotion, and rollback."""

    def __init__(self, db: DatabaseManager):
        self.db = db
        self.ensure_baselines_seeded()

    def ensure_baselines_seeded(self) -> None:
        with self.db.session_scope() as session:
            for item in DEFAULT_BASELINES:
                existing = session.scalars(
                    select(ModelVersionRecord).where(ModelVersionRecord.version_tag == item["version_tag"])
                ).first()
                if existing is None:
                    row = ModelVersionRecord(
                        component=item["component"],
                        version_tag=item["version_tag"],
                        description=item["description"],
                        config_json=json.dumps(item["config"]),
                        is_baseline=True,
                        is_active=True,
                        status="baseline",
                        promoted_by="system_baseline",
                        promoted_at=_utcnow(),
                    )
                    session.add(row)

    def register_candidate(
        self,
        component: str,
        version_tag: str,
        description: str,
        config: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if component not in VALID_COMPONENTS:
            raise ValueError(f"Invalid component '{component}'. Allowed: {sorted(VALID_COMPONENTS)}")
        if not version_tag.strip():
            raise ValueError("version_tag is required.")
        with self.db.session_scope() as session:
            dup = session.scalars(
                select(ModelVersionRecord).where(ModelVersionRecord.version_tag == version_tag.strip())
            ).first()
            if dup is not None:
                raise ValueError(f"Version tag '{version_tag}' already exists.")
            row = ModelVersionRecord(
                component=component,
                version_tag=version_tag.strip(),
                description=description.strip(),
                config_json=json.dumps(config or {}),
                is_baseline=False,
                is_active=False,
                status="candidate",
            )
            session.add(row)
            session.flush()
            return row.to_dict()

    def record_evaluation(
        self,
        version_id: str,
        dataset_name: str,
        metrics: Dict[str, Any],
        passed_gate: bool,
        evaluator_id: str,
        baseline_comparison: Optional[Dict[str, Any]] = None,
        notes: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not evaluator_id or not evaluator_id.strip():
            raise ValueError("evaluator_id is required.")
        with self.db.session_scope() as session:
            ver = session.get(ModelVersionRecord, version_id)
            if ver is None:
                raise ValueError(f"Model version '{version_id}' not found.")
            ev = EvaluationHistoryRecord(
                version_id=version_id,
                component=ver.component,
                dataset_name=dataset_name.strip(),
                metrics_json=json.dumps(metrics),
                baseline_comparison_json=json.dumps(baseline_comparison or {}),
                passed_gate=bool(passed_gate),
                evaluator_id=evaluator_id.strip(),
                notes=(notes or "").strip() or None,
            )
            session.add(ev)
            session.flush()
            return ev.to_dict()

    def promote_version(self, version_id: str, reviewer_id: str) -> Dict[str, Any]:
        """
        Promote a candidate version ONLY IF an independent evaluation record
        with `passed_gate == True` exists for that version.
        """
        if not reviewer_id or not reviewer_id.strip():
            raise ValueError("reviewer_id is required to promote a model version.")
        with self.db.session_scope() as session:
            ver = session.get(ModelVersionRecord, version_id)
            if ver is None:
                raise ValueError(f"Model version '{version_id}' not found.")

            if not ver.is_baseline:
                passing_eval = session.scalars(
                    select(EvaluationHistoryRecord).where(
                        EvaluationHistoryRecord.version_id == version_id,
                        EvaluationHistoryRecord.passed_gate == True,  # noqa: E712
                    )
                ).first()
                if passing_eval is None:
                    raise PromotionGateError(
                        f"Promotion blocked for '{ver.version_tag}': independent evaluation with "
                        "`passed_gate=True` is required before promoting any updated configuration or checkpoint."
                    )

            # Deactivate currently active version for this component (preserving baseline flag!)
            peers = list(
                session.scalars(
                    select(ModelVersionRecord).where(ModelVersionRecord.component == ver.component)
                ).all()
            )
            for p in peers:
                p.is_active = False

            ver.is_active = True
            ver.status = "baseline" if ver.is_baseline else "promoted"
            ver.promoted_by = reviewer_id.strip()
            ver.promoted_at = _utcnow()
            session.flush()
            return ver.to_dict()

    def rollback_to_baseline(self, component: str, reviewer_id: str) -> Dict[str, Any]:
        """Immediately roll back `component` to its preserved baseline version."""
        if component not in VALID_COMPONENTS:
            raise ValueError(f"Invalid component '{component}'.")
        with self.db.session_scope() as session:
            peers = list(
                session.scalars(
                    select(ModelVersionRecord).where(ModelVersionRecord.component == component)
                ).all()
            )
            baseline = next((p for p in peers if p.is_baseline), None)
            if baseline is None:
                raise ValueError(f"No baseline version found for component '{component}'.")
            for p in peers:
                if p.id != baseline.id and p.is_active:
                    p.status = "rolled_back"
                p.is_active = False
            baseline.is_active = True
            baseline.promoted_by = f"rollback:{reviewer_id.strip()}"
            baseline.promoted_at = _utcnow()
            session.flush()
            return baseline.to_dict()

    def list_versions(self, component: Optional[str] = None) -> List[Dict[str, Any]]:
        with self.db.session_scope() as session:
            stmt = select(ModelVersionRecord)
            if component:
                stmt = stmt.where(ModelVersionRecord.component == component)
            stmt = stmt.order_by(ModelVersionRecord.component, desc(ModelVersionRecord.created_at))
            return [r.to_dict() for r in session.scalars(stmt).all()]

    def list_evaluations(self, component: Optional[str] = None, limit: int = 50) -> List[Dict[str, Any]]:
        with self.db.session_scope() as session:
            stmt = select(EvaluationHistoryRecord)
            if component:
                stmt = stmt.where(EvaluationHistoryRecord.component == component)
            stmt = stmt.order_by(desc(EvaluationHistoryRecord.evaluated_at)).limit(limit)
            return [r.to_dict() for r in session.scalars(stmt).all()]
