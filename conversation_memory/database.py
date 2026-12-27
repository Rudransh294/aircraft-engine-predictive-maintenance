#!/opt/anaconda3/bin/python3
"""
database.py — SQLite + SQLAlchemy 2.0 Persistence & Schema Migration Layer
==========================================================================
Manages the persistent SQLite database stored outside publicly served web
directories (`conversation_memory/private_storage/aero_engine_chat.db`).

Features:
  - SQLite WAL mode + foreign key enforcement (`PRAGMA foreign_keys = ON`).
  - Thread-safe `sessionmaker` with context-managed sessions.
  - Idempotent versioned schema creation & migration tracking (`schema_versions`).
  - Configurable `db_path` for clean production and isolated test execution.
"""

from contextlib import contextmanager
import os
from typing import Iterator, Optional

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from conversation_models import Base, SchemaVersion

_HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_STORAGE_ROOT = os.path.join(_HERE, "private_storage")
DEFAULT_DB_PATH = os.path.join(DEFAULT_STORAGE_ROOT, "aero_engine_chat.db")

CURRENT_SCHEMA_VERSION = 2


class DatabaseManager:
    """Encapsulates SQLAlchemy engine, session factory, and schema migrations."""

    def __init__(self, db_path: Optional[str] = None):
        self.db_path = os.path.abspath(db_path or os.getenv("AERO_CHAT_DB_PATH") or DEFAULT_DB_PATH)
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)

        self.engine: Engine = create_engine(
            f"sqlite:///{self.db_path}",
            connect_args={"check_same_thread": False, "timeout": 30},
            future=True,
        )

        @event.listens_for(self.engine, "connect")
        def _set_sqlite_pragmas(dbapi_conn, _connection_record):
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA foreign_keys = ON;")
            cur.execute("PRAGMA journal_mode = WAL;")
            cur.execute("PRAGMA synchronous = NORMAL;")
            cur.close()

        self.SessionLocal = sessionmaker(
            bind=self.engine,
            autoflush=False,
            autocommit=False,
            expire_on_commit=False,
            class_=Session,
        )
        self.init_db()

    def init_db(self) -> None:
        """Create all tables and record initial/incremental schema migrations."""
        Base.metadata.create_all(bind=self.engine)
        with self.session_scope() as session:
            if session.get(SchemaVersion, 1) is None:
                session.add(
                    SchemaVersion(
                        version=1,
                        description=(
                            "Initial persistent conversation memory schema: conversations, "
                            "messages, attachments, engine_contexts, tcn_predictions, "
                            "source_citations, conversation_summaries"
                        ),
                    )
                )
            if session.get(SchemaVersion, 2) is None:
                session.add(
                    SchemaVersion(
                        version=2,
                        description=(
                            "Self-improving learning framework additive tables: feedback_records, "
                            "verified_corrections, model_versions, evaluation_history"
                        ),
                    )
                )

    @contextmanager
    def session_scope(self) -> Iterator[Session]:
        session = self.SessionLocal()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def dispose(self) -> None:
        self.engine.dispose()
