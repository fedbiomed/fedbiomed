# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

"""
Upgrade of a component's database to the version the software needs.

The versions are the revisions in `migrations/versions`.
"""

import glob
import os
import sqlite3
from contextlib import closing
from typing import Any

from alembic import command
from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy import Connection, Engine, NullPool, create_engine, event, inspect

from fedbiomed.common.constants import ErrorNumbers
from fedbiomed.common.exceptions import FedbiomedError
from fedbiomed.common.logger import logger

# Alembic environment: a folder, or `package:folder`
SCRIPT_LOCATION = "fedbiomed.common:migrations"
# Version of the databases created before they recorded one
FIRST_VERSION = "1.0"


def upgrade_database(db_path: str, allow_major: bool = False) -> None:
    """Brings the SQLite file at `db_path` to the latest version, creating it if needed.

    The file is left unchanged on error. Before an upgrade it is copied to
    `<db_path>.v<version>.bak`, which replaces the copy of any previous upgrade.

    Args:
        db_path: Path of the SQLite file.
        allow_major: Whether to apply major versions, which the operator must request.

    Raises:
        FedbiomedError: If the file is newer than the software, needs a major version
            that is not allowed, does not have the tables of a known version, or if
            the upgrade fails.
    """
    # Its transaction holds the write lock from the start: a process waiting for it
    # then finds the database already upgraded
    with _create_engine(f"sqlite:///{db_path}").begin() as connection:
        tables = inspect(connection).get_table_names()
        recorded = MigrationContext.configure(connection).get_current_revision()
        if recorded is None and tables:
            _check_first_version(connection, db_path)
        # Not set for a new file
        current = recorded or (FIRST_VERSION if tables else None)
        pending = _pending_versions(current, db_path)
        if recorded and not pending:
            return

        if current and not allow_major:
            _refuse_major(current, pending, db_path)

        latest = pending[-1] if pending else current
        audit = {
            "operation": "database_migration",
            "database": db_path,
            "from_version": current,
            "to_version": latest,
        }
        try:
            backup = _back_up(db_path, current) if current else None
            if current and not recorded:
                _adopt_first_version(connection)
            command.upgrade(_alembic_config(connection), latest)
            if connection.exec_driver_sql("PRAGMA foreign_key_check").first():
                raise FedbiomedError(
                    f"{ErrorNumbers.FB634.value}: rows refer to missing rows"
                )
        except Exception as e:
            logger.security_event(
                status="failure", error_type=type(e).__name__, **audit
            )
            raise FedbiomedError(
                f"{ErrorNumbers.FB634.value}: Cannot bring {db_path} to version "
                f"{latest}, it was left unchanged: {e}"
            ) from e

    logger.security_event(status="success", **audit)
    if backup:
        _remove_other_backups(db_path, backup)
        logger.info(
            f"Database {db_path} upgraded from version {current} to {latest}. "
            f"Copy of the previous version: {backup}"
        )


def describe_schema(connection: Connection) -> dict[str, dict[str, Any]]:
    """Describes each table, whatever the order of its columns and constraints."""
    inspector = inspect(connection)
    return {
        table: {
            "columns": {
                column["name"]: (
                    str(column["type"]),
                    column["nullable"],
                    column["default"],
                )
                for column in inspector.get_columns(table)
            },
            "primary_key": inspector.get_pk_constraint(table),
            "foreign_keys": sorted(map(str, inspector.get_foreign_keys(table))),
            "unique": sorted(map(str, inspector.get_unique_constraints(table))),
            "checks": sorted(map(str, inspector.get_check_constraints(table))),
            "indexes": sorted(map(str, inspector.get_indexes(table))),
        }
        for table in inspector.get_table_names()
        if table != "alembic_version"
    }


def _create_engine(url: str) -> Engine:
    """Engine for migrations: foreign keys off, write lock taken at begin."""
    # hide_parameters: an error must not carry row values
    engine = create_engine(
        url, poolclass=NullPool, hide_parameters=True, connect_args={"timeout": 30}
    )

    @event.listens_for(engine, "connect")
    def _on_connect(dbapi_connection, _connection_record) -> None:
        # Leaves starting transactions to `_on_begin`, as `Database` does
        dbapi_connection.isolation_level = None
        # Rebuilding a table drops it, which would delete the rows referring to it.
        # Cannot be changed inside a transaction
        dbapi_connection.execute("PRAGMA foreign_keys=OFF")

    @event.listens_for(engine, "begin")
    def _on_begin(connection) -> None:
        connection.exec_driver_sql("BEGIN IMMEDIATE")

    return engine


def _alembic_config(connection: Connection | None = None) -> Config:
    config = Config()
    config.set_main_option("script_location", SCRIPT_LOCATION)
    config.attributes["connection"] = connection
    return config


def _pending_versions(current: str | None, db_path: str) -> list[str]:
    """Versions to apply after `current`, or all for a new file, oldest first."""
    revisions = ScriptDirectory.from_config(_alembic_config()).walk_revisions()
    versions = [revision.revision for revision in revisions][::-1]
    if current is None:
        return versions
    if current not in versions:
        raise FedbiomedError(
            f"{ErrorNumbers.FB634.value}: {db_path} is at version {current}, but this "
            f"Fed-BioMed release only knows versions up to {versions[-1]}. Install the "
            "release that last used this database, or restore the copy made before "
            "its upgrade."
        )
    return versions[versions.index(current) + 1 :]


def _refuse_major(current: str, pending: list[str], db_path: str) -> None:
    """Raises if one of the `pending` versions is major."""
    if any(version.split(".")[0] != current.split(".")[0] for version in pending):
        raise FedbiomedError(
            f"{ErrorNumbers.FB634.value}: {db_path} is at version {current} and needs "
            f"a major upgrade to version {pending[-1]}. Read the release notes, then "
            "run the `database upgrade` command of this component."
        )


def _back_up(db_path: str, version: str) -> str:
    """Copies the file, for its owner only as it holds keys and password hashes."""
    backup = f"{db_path}.v{version}.bak"
    # Renamed once complete, so an interrupted copy is never taken for a backup
    partial = f"{backup}.partial"
    if os.path.exists(partial):
        os.remove(partial)
    os.close(os.open(partial, os.O_CREAT | os.O_EXCL, mode=0o600))
    with (
        closing(sqlite3.connect(db_path)) as source,
        closing(sqlite3.connect(partial)) as target,
    ):
        source.backup(target)
    os.replace(partial, backup)
    return backup


def _remove_other_backups(db_path: str, backup: str) -> None:
    for path in glob.glob(f"{glob.escape(db_path)}.v*.bak"):
        if path != backup:
            os.remove(path)


def _check_first_version(connection: Connection, db_path: str) -> None:
    """Raises if a file without version has tables that are not of the first version."""
    with _create_engine("sqlite://").begin() as reference:
        command.upgrade(_alembic_config(reference), FIRST_VERSION)
        expected = describe_schema(reference)
    different = [
        table
        for table, description in describe_schema(connection).items()
        if description != expected.get(table)
    ]
    if different:
        raise FedbiomedError(
            f"{ErrorNumbers.FB634.value}: {db_path} records no version, and these "
            f"tables are not those of version {FIRST_VERSION}: {', '.join(different)}. "
            "It comes from a development version of Fed-BioMed: move it away to start "
            "with a new database."
        )


def _adopt_first_version(connection: Connection) -> None:
    """Adds the missing tables of the first version, and records it."""
    existing = inspect(connection).get_table_names()
    with _create_engine("sqlite://").begin() as reference:
        command.upgrade(_alembic_config(reference), FIRST_VERSION)
        # Tables, then their indexes
        missing = reference.exec_driver_sql(
            "SELECT tbl_name, sql FROM sqlite_master "
            "WHERE sql IS NOT NULL AND tbl_name <> 'alembic_version' "
            "ORDER BY type DESC"
        ).all()
    for table, sql in missing:
        if table not in existing:
            connection.exec_driver_sql(sql)
    command.stamp(_alembic_config(connection), FIRST_VERSION)
