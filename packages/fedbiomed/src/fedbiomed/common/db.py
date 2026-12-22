# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

"""
Access to the components' databases: the SQLite `Database` with `DatabaseEntry`,
parent of its tables' ORM models (`*Entry` classes).
"""

from __future__ import annotations

import inspect as pyinspect
import re
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from enum import Enum
from functools import cache
from pathlib import Path
from typing import Iterator, List, Optional, Self

from sqlalchemy import Engine, MetaData, create_engine, event, inspect
from sqlalchemy import Enum as SqlEnum
from sqlalchemy.orm import (
    DeclarativeBase,
    MappedAsDataclass,
    ORMExecuteState,
    Session,
)

from fedbiomed.common.constants import ErrorNumbers, _BaseEnum
from fedbiomed.common.db_migrations import upgrade_database
from fedbiomed.common.exceptions import FedbiomedError
from fedbiomed.common.logger import logger


class Database:
    """This process's connections to its component's SQLite file (one per process)."""

    def __init__(self, path: str):
        """Opens the SQLite file at `path`, creating it if needed."""
        # timeout: seconds to wait for another process holding the write lock
        self._engine = create_engine(f"sqlite:///{path}", connect_args={"timeout": 30})
        event.listen(self._engine, "connect", self._on_connect)
        event.listen(self._engine, "begin", self._on_begin)

    def create_tables(self, models: List[type[DeclarativeBase]]) -> None:
        """Creates the tables of `models` that do not exist yet."""
        for model in models:
            # Takes the write lock: processes starting together create it one at a time
            model.__table__.create(self._engine, checkfirst=True)

    @contextmanager
    def transaction(self) -> Iterator[Session]:
        """Session in one transaction: committed at the end, rolled back on error."""
        with Session(self._engine) as session, session.begin():
            yield session

    @staticmethod
    def _on_connect(dbapi_connection, _connection_record) -> None:
        """Turns on foreign keys and leaves starting transactions to `_on_begin`."""
        dbapi_connection.isolation_level = None
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    @staticmethod
    def _on_begin(connection) -> None:
        """Takes the write lock at begin, so checks hold against the other processes."""
        # Waits for another process holding the lock up to the engine's timeout
        connection.exec_driver_sql("BEGIN IMMEDIATE")


def checked_enum(values: type[_BaseEnum]) -> SqlEnum:
    """Column type holding a value of `values`, checked by SQLite."""
    return SqlEnum(*values.list(), native_enum=False, create_constraint=True)


def utc_iso(moment: Optional[datetime] = None) -> str:
    """Value of a date column: `moment`, or now, in UTC ISO-8601 to the second.

    The values compare in time order, so date columns are sorted and compared as text.
    """
    moment = datetime.now(timezone.utc) if moment is None else moment
    return (
        moment.astimezone(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def get_sqlite_path(db_path: str) -> str:
    """Path of the SQLite file for the `db_path` of a component's configuration."""
    return str(Path(db_path).with_suffix(".sqlite"))


# One Database per process: a process only passes its component's path
@cache
def get_database(db_path: str) -> Database:
    """The process's database of a component, at `db_path` with the `.sqlite` suffix.

    Creates the file, or upgrades it to the version the software needs.

    Raises:
        FedbiomedError: If the file cannot be used with this version of the software.
    """
    path = get_sqlite_path(db_path)
    upgrade_database(path)
    return Database(path)


class DatabaseEntry(MappedAsDataclass, DeclarativeBase, kw_only=True):
    """Parent of the ORM models (`*Entry` classes).

    Provides row/dict conversion, security log and FB634 errors.
    """

    # A JSON value changed in place (`tags.append`) is not saved: assign a new value

    # Rebuilding a table to migrate it loses its unnamed constraints. A
    # `CheckConstraint` written as text needs its name: `ck_<table>_<subject>`
    metadata = MetaData(
        naming_convention={
            "ix": "ix_%(column_0_label)s",
            "uq": "uq_%(table_name)s_%(column_0_name)s",
            "ck": "ck_%(table_name)s_%(column_0_name)s",
            "fk": "fk_%(table_name)s_%(column_0_name)s",
        }
    )

    class SecurityLog(Enum):
        """What a model's table writes to the security log."""

        ALL = "all"  # reads and writes
        WRITES = "writes"
        NONE = "none"

    __security_log__ = SecurityLog.ALL
    # Columns whose values never reach the security log
    __sensitive_fields__: tuple[str, ...] = ()
    # Keeps the log lines short: characters logged of each value
    LOGGED_VALUE_MAX_LENGTH = 250
    # Logged in place of a sensitive value
    REDACTED = "<redacted>"

    @classmethod
    def from_dict(cls, data: dict) -> Self:
        """Builds a row from an entry; `None` counts as not given."""
        try:
            return cls(**{k: v for k, v in data.items() if v is not None})
        except TypeError as e:
            raise FedbiomedError(
                f"{ErrorNumbers.FB634.value}: Invalid data input for "
                f"{cls.__tablename__}: {e}"
            ) from e

    def to_dict(self) -> dict:
        """Returns the row's columns as a dict, without the ones that are not set."""
        columns = (attr.key for attr in inspect(self).mapper.column_attrs)
        return {k: v for k in columns if (v := getattr(self, k)) is not None}

    @staticmethod
    def _record_writes(session: Session, _flush_context, _instances) -> None:
        """Records the entries the session is about to insert, update or remove."""
        for operation, entries in (
            ("insert", session.new),
            ("update", session.dirty),
            ("remove", session.deleted),
        ):
            for entry in entries:
                if not isinstance(entry, DatabaseEntry) or (
                    entry.__security_log__ == DatabaseEntry.SecurityLog.NONE
                ):
                    continue
                state = inspect(entry)
                doc_id = state.mapper.primary_key_from_instance(entry)[0]
                if operation == "insert":
                    args = entry.to_dict()
                elif operation == "update":
                    if not session.is_modified(entry):
                        continue
                    args = {
                        attr.key: attr.value
                        for attr in state.attrs
                        if attr.history.has_changes()
                    }
                else:
                    args = {}
                DatabaseEntry._record(session, operation, type(entry), doc_id, args)

    @staticmethod
    def _record_statements(state: ORMExecuteState) -> None:
        """Records ORM statements: reads, and updates or deletes by statement."""
        # Execution parameters carry the key of `session.get`
        args = {**state.statement.compile().params, **(state.parameters or {})}
        for mapper in state.all_mappers:
            if not issubclass(mapper.class_, DatabaseEntry):
                continue
            logged = mapper.class_.__security_log__
            if state.is_select and logged == DatabaseEntry.SecurityLog.ALL:
                operation = "select"
            elif state.is_update and logged != DatabaseEntry.SecurityLog.NONE:
                operation = "update"
            elif state.is_delete and logged != DatabaseEntry.SecurityLog.NONE:
                operation = "remove"
            else:
                continue
            DatabaseEntry._record(state.session, operation, mapper.class_, None, args)

    @staticmethod
    def _record(session: Session, operation: str, model: type, doc_id, args) -> None:
        """Keeps a security event until the transaction ends."""
        # Arguments as written to the log: the model's sensitive values redacted
        parts = []
        for key, value in args.items():
            # Statement parameters are named after their column: `key_1` for `key`
            if re.sub(r"_\d+$", "", key) in model.__sensitive_fields__:
                text = DatabaseEntry.REDACTED
            else:
                text = str(value).strip()
                max_length = DatabaseEntry.LOGGED_VALUE_MAX_LENGTH
                if len(text) > max_length:
                    text = f"{text[:max_length]}..."
            parts.append(f"{key}={text}")

        session.info.setdefault("security_events", []).append(
            {
                "operation": operation,
                "table": model.__tablename__,
                "doc_id": doc_id,
                "db_args": "{" + ", ".join(parts) + "}",
            }
        )

    @staticmethod
    def _write_success(session: Session) -> None:
        """Writes the events of a committed transaction."""
        DatabaseEntry._write_events(session, {"status": "success"})

    @staticmethod
    def _write_failure(session: Session) -> None:
        """Writes the events of a rolled back transaction, with its error if any."""
        outcome = {"status": "failure"}
        error = sys.exc_info()[1]  # the error being handled, which caused the rollback
        if error is not None:
            outcome["error_type"] = type(error).__name__
            outcome["error_message"] = str(error)
        DatabaseEntry._write_events(session, outcome)

    @staticmethod
    def _write_events(session: Session, outcome: dict) -> None:
        """Writes the transaction's recorded events with its outcome."""
        events = session.info.pop("security_events", [])
        if not events:
            return

        # Stack level of the manager code that ran the transaction, past SQLAlchemy
        frame = pyinspect.currentframe()
        # 1: this method, which calls `security_event`
        stacklevel = 1
        while frame is not None and frame.f_globals["__name__"].startswith(
            ("sqlalchemy", "contextlib", "fedbiomed.common.db")
        ):
            frame = frame.f_back
            stacklevel += 1

        for recorded in events:
            logger.security_event(stacklevel=stacklevel, **recorded, **outcome)

    @staticmethod
    def _raise_database_error(context) -> None:
        """Raises FB634 naming the failing table; logs the statement without values."""
        reason = context.original_exception
        logger.debug(f"Database error: {reason}; statement: {context.statement}")
        compiled = getattr(context.execution_context, "compiled", None)
        table = getattr(getattr(compiled, "statement", None), "table", None)
        where = f"{table.name}: " if table is not None else ""
        raise FedbiomedError(f"{ErrorNumbers.FB634.value}: {where}{reason}") from reason


# Every session and engine of the process, which has no other SQLAlchemy database
event.listen(Session, "before_flush", DatabaseEntry._record_writes)
event.listen(Session, "do_orm_execute", DatabaseEntry._record_statements)
event.listen(Session, "after_commit", DatabaseEntry._write_success)
event.listen(Session, "after_rollback", DatabaseEntry._write_failure)
event.listen(Engine, "handle_error", DatabaseEntry._raise_database_error)
