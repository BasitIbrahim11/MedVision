"""SQLAlchemy engine/session management."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.core.config import get_settings


class Base(DeclarativeBase):
    pass


@lru_cache
def get_engine() -> Engine:
    url = get_settings().database_url
    kwargs: dict = {"pool_pre_ping": True}
    if url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
    engine = create_engine(url, **kwargs)
    # RQ forks a work-horse process per job: a forked child must never reuse the parent's pooled
    # connections (shared sockets corrupt protocol state, e.g. duplicate prepared statements).
    os.register_at_fork(after_in_child=lambda: engine.dispose(close=False))
    return engine


@lru_cache
def _session_factory() -> sessionmaker[Session]:
    return sessionmaker(bind=get_engine(), expire_on_commit=False)


def get_db() -> Iterator[Session]:
    """FastAPI dependency."""
    db = _session_factory()()
    try:
        yield db
    finally:
        db.close()


@contextmanager
def session_scope() -> Iterator[Session]:
    """For workers/scripts: commit on success, roll back on error."""
    db = _session_factory()()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


_INIT_LOCK_ID = 0x4D454456  # arbitrary constant ("MEDV") naming the schema-creation advisory lock


def init_db() -> None:
    """Create missing tables.

    The API workers and both RQ workers call this at start-up; on an empty PostgreSQL database
    concurrent CREATE TABLE statements collide (duplicate pg_type rows), so creation is serialised
    with a transaction-scoped advisory lock. The lock is released when the transaction ends.
    """
    from app import db_models  # noqa: F401  (register tables)

    engine = get_engine()
    with engine.begin() as conn:
        if engine.dialect.name == "postgresql":
            conn.execute(text("SELECT pg_advisory_xact_lock(:id)"), {"id": _INIT_LOCK_ID})
        Base.metadata.create_all(conn)
        _add_missing_columns(conn)
        _migrate_legacy_roles(conn)


# Additive columns introduced after a database was created (no Alembic yet: see docs/CAPABILITIES.md).
# create_all() never alters existing tables, so each new nullable column is added here, idempotently.
ADDITIVE_COLUMNS = [
    ("conversations", "study_id", "VARCHAR(32) REFERENCES studies(id) ON DELETE CASCADE"),
    ("users", "permissions", "JSON"),
    ("users", "token_version", "INTEGER NOT NULL DEFAULT 0"),
    ("users", "must_change_password", "BOOLEAN NOT NULL DEFAULT FALSE"),
    ("users", "created_by", "VARCHAR(32)"),
    ("comparisons", "detail", "VARCHAR(16) NOT NULL DEFAULT 'balanced'"),
    ("users", "pending_approval", "BOOLEAN NOT NULL DEFAULT FALSE"),
    ("users", "deleted_at", "TIMESTAMP WITH TIME ZONE"),
    ("studies", "specimen", "VARCHAR(64) NOT NULL DEFAULT ''"),
    ("batch_items", "treatment_id", "VARCHAR(32)"),
]


def _add_missing_columns(conn) -> None:
    from sqlalchemy import inspect

    insp = inspect(conn)
    for table, column, ddl in ADDITIVE_COLUMNS:
        if column not in {c["name"] for c in insp.get_columns(table)}:
            conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}"))


def _migrate_legacy_roles(conn) -> None:
    """Earlier role and permission models -> the current one, keeping every user's effective access:
    * roles clinician / researcher -> Standard User (clinicians keep finding review as an individual grant);
    * a stored explicit permission list (earlier versions) -> overrides of the role defaults, after mapping the old
      permission ids onto the section-based catalogue."""
    import json

    from app.core.security import LEGACY_ROLES, OVERRIDES_VERSION, migrate_overrides

    as_json = "CAST(:perms AS JSON)" if conn.dialect.name == "postgresql" else ":perms"
    for old, (new, overrides) in LEGACY_ROLES.items():
        conn.execute(
            text(f"UPDATE users SET role = :new, permissions = {as_json} WHERE role = :old"),
            {"new": new, "old": old, "perms": json.dumps(overrides) if overrides is not None else None},
        )
    for uid, role, perms in conn.execute(
        text("SELECT id, role, permissions FROM users WHERE permissions IS NOT NULL")
    ):
        value = json.loads(perms) if isinstance(perms, str) else perms
        if isinstance(value, dict) and value.get("v") == OVERRIDES_VERSION:
            continue
        new = migrate_overrides(role, value) if role != "admin" else None
        conn.execute(
            text(f"UPDATE users SET permissions = {as_json} WHERE id = :id"),
            {"id": uid, "perms": json.dumps(new) if new is not None else None},
        )
