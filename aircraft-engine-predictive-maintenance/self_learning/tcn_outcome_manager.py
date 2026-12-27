#!/opt/anaconda3/bin/python3
"""
tcn_outcome_manager.py — Separate Verified Engine Outcomes Database (Task 6)
============================================================================
Maintains a dedicated SQLite database (`self_learning/private_storage/tcn_outcomes.db`)
strictly separated from conversational chat records and uploaded CSVs to track
TCN predictions alongside independently verified actual end-of-life (RUL) outcomes.

Strict anti-collapse & safety guarantees:
  1. Uploaded CSVs and thumbs-up/thumbs-down user ratings are NEVER accepted as
     verified actual RUL labels.
  2. Refuses to train the TCN on its own predictions (`model_self_prediction` or
     copied predicted RUL rejected).
  3. Performs ZERO automatic TCN retraining — prepares audited, verified manifests
     only for future controlled offline fine-tuning once sufficient verified
     labelled trajectories exist.
"""

from contextlib import contextmanager
import datetime
import json
import os
import uuid
from typing import Any, Dict, Iterator, List, Optional

from sqlalchemy import Boolean, DateTime, Float, Integer, String, Text, create_engine, desc, event, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

_HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUTCOMES_DB_PATH = os.path.join(_HERE, "private_storage", "tcn_outcomes.db")

ALLOWED_VERIFIED_DATA_SOURCES = {
    "simulated_cmapss_ground_truth",
    "verified_maintenance_log",
    "test_cell_run_to_failure",
    "overhaul_teardown_report",
}
DISALLOWED_LABEL_SOURCES = {
    "uploaded_csv_unverified",
    "user_rating",
    "thumbs_up",
    "model_self_prediction",
    "llm_estimate",
}


def _utcnow() -> datetime.datetime:
    return datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)


def _new_id() -> str:
    return "out_" + uuid.uuid4().hex[:12]


class OutcomeBase(DeclarativeBase):
    pass


class TCNOutcomeRecord(OutcomeBase):
    __tablename__ = "tcn_verified_outcomes"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_new_id)
    engine_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    sensor_data_ref: Mapped[str] = mapped_column(String(512), nullable=False)
    tcn_checkpoint_version: Mapped[str] = mapped_column(String(128), nullable=False)
    prediction_cycle: Mapped[int] = mapped_column(Integer, nullable=False)
    predicted_rul: Mapped[float] = mapped_column(Float, nullable=False)
    verified_actual_rul: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    eol_definition: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    prediction_error: Mapped[Optional[float]] = mapped_column(Float, nullable=True)  # pred - actual
    data_source: Mapped[str] = mapped_column(String(64), nullable=False, default="uploaded_csv_unverified")
    operating_conditions_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    verification_status: Mapped[str] = mapped_column(String(32), nullable=False, default="unverified", index=True)
    verifier_id: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    verification_notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    eligible_for_offline_training: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, index=True)
    created_at: Mapped[datetime.datetime] = mapped_column(DateTime, default=_utcnow, nullable=False)
    verified_at: Mapped[Optional[datetime.datetime]] = mapped_column(DateTime, nullable=True)

    def to_dict(self) -> Dict[str, Any]:
        try:
            op_cond = json.loads(self.operating_conditions_json) if self.operating_conditions_json else {}
        except Exception:
            op_cond = {}
        return {
            "id": self.id,
            "engine_id": self.engine_id,
            "sensor_data_ref": self.sensor_data_ref,
            "tcn_checkpoint_version": self.tcn_checkpoint_version,
            "prediction_cycle": self.prediction_cycle,
            "predicted_rul": self.predicted_rul,
            "verified_actual_rul": self.verified_actual_rul,
            "eol_definition": self.eol_definition,
            "prediction_error": self.prediction_error,
            "data_source": self.data_source,
            "operating_conditions": op_cond,
            "verification_status": self.verification_status,
            "verifier_id": self.verifier_id,
            "verification_notes": self.verification_notes,
            "eligible_for_offline_training": bool(self.eligible_for_offline_training),
            "created_at": self.created_at.isoformat() + "Z",
            "verified_at": self.verified_at.isoformat() + "Z" if self.verified_at else None,
        }


class TCNOutcomeManager:
    """Dedicated database manager for verified engine outcomes (zero automatic retraining)."""

    def __init__(self, db_path: Optional[str] = None):
        self.db_path = os.path.abspath(db_path or os.getenv("AERO_TCN_OUTCOMES_DB_PATH") or DEFAULT_OUTCOMES_DB_PATH)
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self.engine = create_engine(
            f"sqlite:///{self.db_path}",
            connect_args={"check_same_thread": False, "timeout": 30},
            future=True,
        )

        @event.listens_for(self.engine, "connect")
        def _pragmas(dbapi_conn, _):
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA journal_mode = WAL;")
            cur.execute("PRAGMA synchronous = NORMAL;")
            cur.close()

        self.SessionLocal = sessionmaker(bind=self.engine, expire_on_commit=False, class_=Session)
        OutcomeBase.metadata.create_all(bind=self.engine)

    @contextmanager
    def _scope(self) -> Iterator[Session]:
        s = self.SessionLocal()
        try:
            yield s
            s.commit()
        except Exception:
            s.rollback()
            raise
        finally:
            s.close()

    def dispose(self) -> None:
        self.engine.dispose()

    def record_prediction_outcome(
        self,
        engine_id: str,
        sensor_data_ref: str,
        tcn_checkpoint_version: str,
        prediction_cycle: int,
        predicted_rul: float,
        data_source: str = "uploaded_csv_unverified",
        operating_conditions: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Log an unverified prediction outcome stub (`verification_status='unverified'`,
        `verified_actual_rul=None`, `eligible_for_offline_training=False`).
        Uploaded CSV data is NEVER treated as verified ground-truth RUL.
        """
        with self._scope() as session:
            row = TCNOutcomeRecord(
                engine_id=str(engine_id),
                sensor_data_ref=str(sensor_data_ref),
                tcn_checkpoint_version=str(tcn_checkpoint_version),
                prediction_cycle=int(prediction_cycle),
                predicted_rul=float(predicted_rul),
                verified_actual_rul=None,
                eol_definition=None,
                prediction_error=None,
                data_source=str(data_source or "uploaded_csv_unverified"),
                operating_conditions_json=json.dumps(operating_conditions or {}),
                verification_status="unverified",
                eligible_for_offline_training=False,
            )
            session.add(row)
            session.flush()
            return row.to_dict()

    def verify_outcome_label(
        self,
        outcome_id: str,
        verified_actual_rul: float,
        eol_definition: str,
        data_source: str,
        verifier_id: str,
        verification_notes: Optional[str] = None,
        label_origin: str = "independent_ground_truth",
    ) -> Dict[str, Any]:
        """
        Attach an independently verified actual RUL label to a recorded engine outcome.
        Blocks self-training (predicted RUL as label) and unverified user ratings.
        """
        if not verifier_id or not verifier_id.strip():
            raise ValueError("verifier_id is required to verify an engine outcome.")
        if not eol_definition or not eol_definition.strip():
            raise ValueError("eol_definition (actual failure or end-of-life definition) is required.")
        if float(verified_actual_rul) < 0.0:
            raise ValueError("verified_actual_rul must be >= 0.")

        origin_low = str(label_origin or "").strip().lower()
        ds_low = str(data_source or "").strip().lower()
        if origin_low in DISALLOWED_LABEL_SOURCES or ds_low in DISALLOWED_LABEL_SOURCES:
            raise ValueError(
                f"Blocked: cannot verify TCN training label from '{data_source}' / '{label_origin}'. "
                "Never train the TCN on its own predictions, unverified CSVs, or user chat ratings."
            )
        if ds_low not in ALLOWED_VERIFIED_DATA_SOURCES:
            raise ValueError(
                f"Unapproved verified data_source '{data_source}'. "
                f"Allowed: {sorted(ALLOWED_VERIFIED_DATA_SOURCES)}"
            )

        with self._scope() as session:
            row = session.get(TCNOutcomeRecord, outcome_id)
            if row is None:
                raise ValueError(f"Outcome record '{outcome_id}' not found.")
            actual_val = float(verified_actual_rul)
            row.verified_actual_rul = actual_val
            row.eol_definition = eol_definition.strip()
            row.prediction_error = round(float(row.predicted_rul) - actual_val, 4)
            row.data_source = ds_low
            row.verification_status = "verified_labelled"
            row.verifier_id = verifier_id.strip()
            row.verification_notes = (verification_notes or "").strip() or None
            row.eligible_for_offline_training = True
            row.verified_at = _utcnow()
            session.flush()
            return row.to_dict()

    def reject_outcome(self, outcome_id: str, verifier_id: str, reason: str) -> Dict[str, Any]:
        with self._scope() as session:
            row = session.get(TCNOutcomeRecord, outcome_id)
            if row is None:
                raise ValueError(f"Outcome record '{outcome_id}' not found.")
            row.verification_status = "rejected"
            row.verifier_id = verifier_id.strip()
            row.verification_notes = reason.strip()
            row.eligible_for_offline_training = False
            row.verified_at = _utcnow()
            session.flush()
            return row.to_dict()

    def list_outcomes(self, status: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
        with self._scope() as session:
            stmt = select(TCNOutcomeRecord)
            if status:
                stmt = stmt.where(TCNOutcomeRecord.verification_status == status)
            stmt = stmt.order_by(desc(TCNOutcomeRecord.created_at)).limit(limit)
            return [r.to_dict() for r in session.scalars(stmt).all()]

    def export_offline_training_manifest(self, min_required_trajectories: int = 20) -> Dict[str, Any]:
        """
        Prepare a manifest of ONLY verified labelled engine trajectories eligible
        for future controlled offline fine-tuning (never retrains automatically).
        """
        verified = [
            r for r in self.list_outcomes(status="verified_labelled", limit=10000)
            if r.get("eligible_for_offline_training") and r.get("verified_actual_rul") is not None
        ]
        errors = [abs(r["prediction_error"]) for r in verified if r.get("prediction_error") is not None]
        mean_abs_err = round(sum(errors) / len(errors), 4) if errors else None
        return {
            "automatic_retraining_enabled": False,
            "verified_trajectories_count": len(verified),
            "min_recommended_for_offline_finetuning": min_required_trajectories,
            "ready_for_controlled_offline_finetuning": len(verified) >= min_required_trajectories,
            "verified_mean_abs_error": mean_abs_err,
            "trajectories": verified,
        }
