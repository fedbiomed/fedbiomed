# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

"""
Upgrade of a component's database to the version the software needs.

Each type of component has its own versions: the revisions in the
`migrations/versions` folder of its package.
"""

import glob
import os
import sqlite3
import warnings
from contextlib import closing

from alembic import command
from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy import Connection, Engine, NullPool, create_engine, event, inspect

from fedbiomed.common.constants import ErrorNumbers
from fedbiomed.common.exceptions import FedbiomedError, FedbiomedVersionError
from fedbiomed.common.logger import logger

# Locations are a folder, or `package:folder`
# Alembic environment, shared by the types of component
SCRIPT_LOCATION = "fedbiomed.common:migrations"
# Revisions of each type of component
VERSION_LOCATIONS = {
    "NODE": "fedbiomed.node:migrations/versions",
    "RESEARCHER": "fedbiomed.researcher:migrations/versions",
}
# Modules defining the tables of each type of component, compared with the revisions
MODELS = {
    "NODE": (
        "fedbiomed.common.db_entries",
        "fedbiomed.common.jobs",
        "fedbiomed.node.db_entries",
        "fedbiomed_node_api.db_entries",
    ),
    "RESEARCHER": ("fedbiomed.common.db_entries",),
}


def upgrade_database(db_path: str, component_type: str, *, audit: bool = True) -> None:
    """Brings the SQLite file at `db_path` to the latest version, creating it if needed.

    The file is left unchanged on error. Before an upgrade it is copied to
    `<db_path>.v<version>.bak`, which replaces the copy of any previous upgrade.

    Args:
        db_path: Path of the SQLite file.
        component_type: Type of the component, `NODE` or `RESEARCHER`.
        audit: Whether to write the `database_migration` security event. False for a
            caller that writes its own.

    Raises:
        FedbiomedVersionError: If the file is newer than the software, or records no
            version.
        FedbiomedError: If the revisions do not form a single history, or the upgrade
            fails.
    """
    # Its transaction holds the write lock from the start: a process waiting for it
    # then finds the database already upgraded
    with _create_engine(f"sqlite:///{db_path}").begin() as connection:
        config = _alembic_config(component_type, connection)
        revisions = ScriptDirectory.from_config(config)
        current = _recorded_version(connection, db_path)
        latest = _latest_version(revisions, component_type)
        if current == latest:
            return

        if current and current not in {r.revision for r in revisions.walk_revisions()}:
            raise FedbiomedVersionError(
                f"{ErrorNumbers.FB634.value}: {db_path} is at version {current}, but "
                f"this Fed-BioMed release only knows versions up to {latest}. Install "
                "the release that last used this database, or restore the copy made "
                "before its upgrade."
            )

        audit_event = {
            "operation": "database_migration",
            "database": db_path,
            "from_version": current,
            "to_version": latest,
        }
        try:
            backup = _back_up(db_path, current) if current else None
            command.upgrade(config, latest)
            if connection.exec_driver_sql("PRAGMA foreign_key_check").first():
                raise sqlite3.IntegrityError("rows refer to missing rows")
            # Here rather than at the end of the block, to record its failure too
            connection.commit()
        except Exception as e:
            if audit:
                logger.security_event(
                    status="failure", error_type=type(e).__name__, **audit_event
                )
            # SQL errors already come as FB634 errors
            reason = str(e).removeprefix(f"{ErrorNumbers.FB634.value}: ")
            raise FedbiomedError(
                f"{ErrorNumbers.FB634.value}: Cannot bring {db_path} to version "
                f"{latest}, it was left unchanged: {reason}"
            ) from e

    if audit:
        logger.security_event(status="success", **audit_event)
    if backup:
        _remove_other_backups(db_path, backup)
        # A warning, to show at the default log level
        logger.warning(
            f"Database {db_path} upgraded from version {current} to {latest}. "
            f"Copy of the previous version: {backup}"
        )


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


def _alembic_config(
    component_type: str, connection: Connection | None = None
) -> Config:
    config = Config()
    config.set_main_option("script_location", SCRIPT_LOCATION)
    config.set_main_option("path_separator", "newline")
    config.set_main_option("version_locations", VERSION_LOCATIONS[component_type])
    config.attributes["connection"] = connection
    return config


def _latest_version(revisions: ScriptDirectory, component_type: str) -> str:
    """Latest revision, provided the revisions form a single history."""
    try:
        with warnings.catch_warnings():
            # Otherwise Alembic keeps one of the files and ignores the other
            warnings.filterwarnings(
                "error", message="Revision .* is present more than once"
            )
            heads = revisions.get_heads()
    except UserWarning as e:
        raise FedbiomedError(
            f"{ErrorNumbers.FB634.value}: {e} in the {component_type} database "
            "revisions. Give each revision its own version: see "
            "docs/developer/database-migrations.md"
        ) from e
    if len(heads) != 1:
        raise FedbiomedError(
            f"{ErrorNumbers.FB634.value}: The {component_type} database revisions "
            f"have several latest versions: {', '.join(sorted(heads))}. Each version "
            "must follow the previous one: see docs/developer/database-migrations.md"
        )
    return heads[0]


def _recorded_version(connection: Connection, db_path: str) -> str | None:
    """Version of the file, or None if it is new."""
    version = MigrationContext.configure(connection).get_current_revision()
    if version is None and inspect(connection).get_table_names():
        raise FedbiomedVersionError(
            f"{ErrorNumbers.FB634.value}: {db_path} records no version. It comes from "
            "a development version of Fed-BioMed: move it away to start with a new "
            "database."
        )
    return version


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
