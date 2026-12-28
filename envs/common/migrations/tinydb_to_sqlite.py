# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

# TODO: remove the TinyDB migration before v7.0

"""Copies the TinyDB databases of Fed-BioMed v6.5 and before into SQLite.

Run by a component that finds its TinyDB files, before it opens its database.
Best effort: a row that cannot be migrated is skipped and reported. The TinyDB
files are only read, and an existing SQLite file is never changed.

The SQLite file is the database named in the component's configuration.

Usage: python tinydb_to_sqlite.py CONFIG_FILE TINYDB_FILE [TINYDB_FILE ...]
"""

import argparse
import base64
import dataclasses
import json
import os
import sqlite3
import sys
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Callable

from fedbiomed.common.constants import ErrorNumbers
from fedbiomed.common.db import DatabaseEntry, get_database, utc_iso
from fedbiomed.common.db_entries import CertificateEntry, SecaggEntry
from fedbiomed.common.exceptions import FedbiomedError
from fedbiomed.common.logger import logger
from fedbiomed.common.utils import get_component_config
from fedbiomed.node.db_entries import (
    ChannelEntry,
    DatasetEntry,
    DlbEntry,
    DlpEntry,
    DynamicDatasetEntry,
    NodeConnectionStateEntry,
    NodeStateEntry,
    TrainingPlanEntry,
)
from sqlalchemy import func, inspect, select
from sqlalchemy.exc import SQLAlchemyError


@dataclasses.dataclass
class TableReport:
    """What the migration did with the rows of one TinyDB table."""

    read: int = 0
    migrated: int = 0
    skipped: list[str] = dataclasses.field(default_factory=list)
    dropped_fields: set[str] = dataclasses.field(default_factory=set)
    note: str | None = None


class TinyDBMigration:
    """Best-effort copy of a component's TinyDB tables into its SQLite database."""

    # SQLite model of each TinyDB table: the names are those in the old files, keep them
    TABLE_MODELS = {
        "Dlbs": DlbEntry,
        "Dlps": DlpEntry,
        "Datasets": DatasetEntry,
        "DynamicDatasets": DynamicDatasetEntry,
        "TrainingPlans": TrainingPlanEntry,
        "ChannelManager": ChannelEntry,
        "Node_states": NodeStateEntry,
        "SecaggManager": SecaggEntry,
        "Certificates": CertificateEntry,
        "NodeConnectionState": NodeConnectionStateEntry,
        "NodeConnectionStateHistory": NodeConnectionStateEntry,
    }
    # TinyDB tables of the GUI, whose models are in an optional package
    GUI_TABLES = ("Users", "Requests")
    # TinyDB tables that are not migrated, with the reason
    DROPPED_TABLES = {
        "NodeProcessState": "the node records its state again when it starts",
        "NodeProcessStateHistory": "no longer kept",
    }
    # Training plan dates before SQLite, in the node's local time
    TRAINING_PLAN_DATE_FORMAT = "%d-%m-%Y %H:%M:%S.%f"

    def __init__(self, db_path: str):
        """Migration into the SQLite database of the component at `db_path`."""
        self._database = get_database(db_path)
        self.report: dict[str, TableReport] = {}

    @staticmethod
    def read_tinydb(path: str) -> dict[str, list[Any]]:
        """Tables of a TinyDB file, each with its rows in insertion order.

        Raises:
            FedbiomedError: the file cannot be read or is not a TinyDB file.
        """
        try:
            with open(path, encoding="utf-8") as file:
                # TinyDB leaves the file empty until a first row is written
                content = json.loads(file.read() or "{}")
        except (OSError, ValueError) as e:
            raise FedbiomedError(
                f"{ErrorNumbers.FB634.value}: Cannot read TinyDB file {path}"
            ) from e

        # A TinyDB file maps each table name to its rows, keyed by document id
        if not isinstance(content, dict) or not all(
            isinstance(rows, dict) and all(doc_id.isdigit() for doc_id in rows)
            for rows in content.values()
        ):
            raise FedbiomedError(
                f"{ErrorNumbers.FB634.value}: {path} is not a TinyDB file"
            )

        return {
            table: [rows[doc_id] for doc_id in sorted(rows, key=int)]
            for table, rows in content.items()
        }

    def migrate(self, tables: dict[str, list[Any]]) -> None:
        """Migrates the TinyDB `tables`, parents before the rows that refer to them.

        Raises:
            FedbiomedError: the GUI tables need a package that is not installed.
        """
        tables = dict(tables)
        models = {**self.TABLE_MODELS, **self._gui_models(tables)}
        targets = {models[table] for table in tables if table in models}
        if targets & {DatasetEntry, DynamicDatasetEntry}:
            # Their foreign keys need these tables, even without rows to migrate
            targets |= {DlpEntry, DatasetEntry}
        self._database.create_tables(list(targets))

        for table, reason in self.DROPPED_TABLES.items():
            if table in tables:
                self.report[table] = TableReport(
                    read=len(tables.pop(table)), note=f"not migrated: {reason}"
                )

        # From a TinyDB table, by name, to the SQLite table of a model
        self._copy(tables, "Dlbs", DlbEntry, self._wrap_dlb)
        self._copy(tables, "Dlps", DlpEntry)
        dataset_ids = self._copy(tables, "Datasets", DatasetEntry)
        self._migrate_dynamic_datasets(tables, dataset_ids)
        self._copy(tables, "TrainingPlans", TrainingPlanEntry, self._training_plan)
        self._copy(tables, "ChannelManager", ChannelEntry, self._channel)
        self._copy(tables, "Node_states", NodeStateEntry, self._node_state)
        for table in ("SecaggManager", "Certificates"):
            self._copy(tables, table, models[table])
        self._migrate_connection_states(tables)
        for table in self.GUI_TABLES:
            self._copy(tables, table, models.get(table), self._gui_dates)
        if "Users" in self.report:
            self._note_missing_admin(models["Users"])

        for table, rows in tables.items():
            if rows:
                self.report[table] = TableReport(
                    read=len(rows), note="not migrated: unknown table"
                )

    def format_report(self) -> str:
        """The report as text: counts per table, then the skipped rows and fields."""
        lines = [f"{'Table':<28}{'read':>6}{'migrated':>10}{'skipped':>9}"]
        for table, report in self.report.items():
            lines.append(
                f"{table:<28}{report.read:>6}{report.migrated:>10}"
                f"{len(report.skipped):>9}"
            )
            if report.note:
                lines.append(f"    {report.note}")
            if report.dropped_fields:
                lines.append(
                    f"    fields not migrated: {', '.join(sorted(report.dropped_fields))}"
                )
            lines.extend(f"    skipped {skipped}" for skipped in report.skipped)
        return "\n".join(lines)

    @classmethod
    def _gui_models(cls, tables: dict[str, list[Any]]) -> dict[str, type]:
        """SQLite models of the GUI tables, when `tables` holds some."""
        if not any(table in tables for table in cls.GUI_TABLES):
            return {}
        try:
            # Optional dependency: only a node with a GUI has it
            from fedbiomed_node_api.db_entries import UserEntry, UserRequestEntry
        except ImportError as e:
            raise FedbiomedError(
                f"{ErrorNumbers.FB634.value}: The GUI database needs the "
                "fedbiomed-node-api package to be migrated. Nothing was migrated. "
                "Install it with `pip install fedbiomed[node-api]`."
            ) from e
        return {"Users": UserEntry, "Requests": UserRequestEntry}

    def _note_missing_admin(self, users: type[DatabaseEntry]) -> None:
        """Reports when no admin account was migrated: the GUI then adds its default."""
        with self._database.transaction() as session:
            admins = session.scalar(
                select(func.count())
                .select_from(users)
                .where(users.user_role == users.Role.ADMIN.value)
            )
        if not admins:
            self.report["Users"].note = (
                "no admin account was migrated: the GUI creates the default one "
                "from config_gui.ini"
            )

    def _copy(
        self,
        tables: dict[str, list[Any]],
        table: str,
        model: type[DatabaseEntry],
        convert: Callable[[dict], dict] | None = None,
    ) -> set:
        """Migrates the rows of `table`, if present, converted by `convert`.

        Returns:
            The ids of the migrated rows.
        """
        if table not in tables:
            return set()
        primary_key = inspect(model).primary_key[0].name
        migrated = set()
        for row in self._rows(table, tables.pop(table)):
            if self._insert(table, model, row, convert):
                migrated.add(row.get(primary_key))
        return migrated

    def _rows(self, table: str, rows: list[Any]) -> list[dict]:
        """The rows of `table` that are objects; the others are skipped and reported."""
        report = self.report.setdefault(table, TableReport())
        report.read += len(rows)
        valid = [row for row in rows if isinstance(row, dict)]
        report.skipped.extend(["row that is not an object"] * (len(rows) - len(valid)))
        return [dict(row) for row in valid]

    def _insert(
        self,
        table: str,
        model: type[DatabaseEntry],
        row: dict,
        convert: Callable[[dict], dict] | None = None,
    ) -> bool:
        """Writes `row` of `table` as a `model` row; skips and reports it on failure."""
        try:
            values = convert(dict(row)) if convert else row
        except (TypeError, ValueError) as e:
            self._skip(table, model, row, f"invalid value: {e}")
            return False

        fields = {field.name for field in dataclasses.fields(model) if field.init}
        self.report[table].dropped_fields.update(values.keys() - fields)
        try:
            with self._database.transaction() as session:
                session.add(
                    model.from_dict({k: values[k] for k in values.keys() & fields})
                )
        except (FedbiomedError, SQLAlchemyError, TypeError, ValueError) as e:
            self._skip(table, model, row, str(e))
            return False
        self.report[table].migrated += 1
        return True

    def _skip(
        self, table: str, model: type[DatabaseEntry], row: dict, reason: str
    ) -> None:
        """Reports `row` of `table` as skipped, named by its id."""
        row_id = row.get(inspect(model).primary_key[0].name, "row without id")
        self.report[table].skipped.append(f"{row_id}: {reason}")

    @staticmethod
    def _wrap_dlb(row: dict) -> dict:
        """A block is stored as its serialized form, which the TinyDB row is."""
        return {"dlb_id": row.get("dlb_id"), "content": row}

    @classmethod
    def _training_plan(cls, row: dict) -> dict:
        """Training plan dates from local time to UTC; unknown formats kept."""
        for date in ("date_registered", "date_last_action") & row.keys():
            try:
                row[date] = utc_iso(
                    datetime.strptime(row[date], cls.TRAINING_PLAN_DATE_FORMAT)
                )
            except (TypeError, ValueError):
                pass
        return row

    @staticmethod
    def _channel(row: dict) -> dict:
        """Channel key from base64 text to bytes."""
        row["local_key"] = base64.b64decode(row.get("local_key"), validate=True)
        return row

    @staticmethod
    def _node_state(row: dict) -> dict:
        """Node state fields, stored beside the header before SQLite, under `state_entries`."""
        header = ("state_id", "experiment_id", "version_node_id")
        return {
            **{key: row[key] for key in header & row.keys()},
            "state_entries": {k: v for k, v in row.items() if k not in header},
        }

    @staticmethod
    def _gui_dates(row: dict) -> dict:
        """GUI dates to UTC; unknown formats kept.

        Dates were written in local ISO-8601, except the default admin's: UTC `ctime`.
        """
        for date in ("creation_date", "last_login") & row.keys():
            try:
                row[date] = utc_iso(datetime.fromisoformat(row[date]))
                continue
            except (TypeError, ValueError):
                pass
            try:
                moment = datetime.strptime(row[date], "%a %b %d %H:%M:%S %Y")
            except (TypeError, ValueError):
                continue
            row[date] = utc_iso(moment.replace(tzinfo=timezone.utc))
        return row

    def _migrate_dynamic_datasets(
        self, tables: dict[str, list[Any]], dataset_ids: set
    ) -> None:
        """Migrates dynamic datasets, each after its parent.

        Before SQLite, `parent_dataset_id` named either a dataset or a dynamic dataset.
        """
        if "DynamicDatasets" not in tables:
            return
        dynamic_ids = set()
        pending = self._rows("DynamicDatasets", tables.pop("DynamicDatasets"))
        while pending:
            waiting = []
            for row in pending:
                parent = row.pop("parent_dataset_id", None)
                if parent in dataset_ids:
                    row["parent_dataset_id"] = parent
                elif parent in dynamic_ids:
                    row["parent_dynamic_id"] = parent
                else:
                    row["parent_dataset_id"] = parent
                    waiting.append(row)
                    continue
                if self._insert("DynamicDatasets", DynamicDatasetEntry, row):
                    dynamic_ids.add(row.get("dataset_id"))
            if len(waiting) == len(pending):
                break
            pending = waiting

        for row in pending:
            self._skip(
                "DynamicDatasets",
                DynamicDatasetEntry,
                row,
                f"parent dataset {row['parent_dataset_id']} was not migrated",
            )

    def _migrate_connection_states(self, tables: dict[str, list[Any]]) -> None:
        """Migrates the connection history, whose newest row is the current state.

        Each state was written to both tables, so the current state is only
        migrated when the history no longer holds it.
        """
        current = tables.pop("NodeConnectionState", [])
        history = tables.pop("NodeConnectionStateHistory", [])
        source = "NodeConnectionStateHistory" if history else "NodeConnectionState"
        if history or current:
            self._copy({source: history or current}, source, NodeConnectionStateEntry)
        if history and current:
            self.report["NodeConnectionState"] = TableReport(
                read=len(current),
                note="not migrated: same state as the newest history row",
            )


def main() -> None:
    """Migrates the TinyDB files given on the command line and logs the report."""
    parser = argparse.ArgumentParser(
        description="Copies the TinyDB databases of a component into SQLite."
    )
    parser.add_argument(
        "config",
        help="Configuration file of the component, which names the database to create",
    )
    parser.add_argument(
        "sources",
        nargs="+",
        help="TinyDB files of the component: its own and, on a node, its GUI's",
    )
    args = parser.parse_args()

    tables = {}
    try:
        db = get_component_config(args.config)["default"]["db"]
        # The configuration may still name the TinyDB file
        database = os.path.abspath(
            Path(args.config).parent / Path(db).with_suffix(".sqlite")
        )
        # A warning, to show at the default log level
        logger.warning(
            f"The database path is the one in the configuration file {args.config}: "
            f"{database}"
        )

        # The migration runs once, into a database that does not exist yet
        if os.path.exists(database):
            with closing(sqlite3.connect(database)) as connection:
                (migrated,) = connection.execute("PRAGMA user_version").fetchone()
            if migrated:
                raise FedbiomedError(
                    f"{ErrorNumbers.FB634.value}: {database} already exists: the "
                    "migration was already done, and runs only once. Nothing was "
                    "changed."
                )
            raise FedbiomedError(
                f"{ErrorNumbers.FB634.value}: {database} already exists and does "
                "not come from a migration. Move it away to migrate the old "
                "databases. Nothing was changed."
            )

        for source in args.sources:
            for table, rows in TinyDBMigration.read_tinydb(source).items():
                tables.setdefault(table, []).extend(rows)

        # Built aside, so that an interrupted migration leaves no database behind
        with TemporaryDirectory(dir=os.path.dirname(database)) as folder:
            building = os.path.join(folder, "db.sqlite")
            migration = TinyDBMigration(building)
            migration.migrate(tables)
            # Marks the database as migrated, for the component to check
            with closing(sqlite3.connect(building)) as connection:
                connection.execute("PRAGMA user_version = 1")
            # Another process may have created it in the meantime
            if os.path.exists(database):
                raise FedbiomedError(
                    f"{ErrorNumbers.FB634.value}: {database} was created by "
                    "another process during the migration. Nothing was changed."
                )
            os.replace(building, database)
    except FedbiomedError as e:
        sys.exit(str(e))
    # A warning, for the skipped rows to show at the default log level
    logger.warning(
        f"Migration successful: {', '.join(args.sources)} migrated into "
        f"{database}. The old files were not changed and are no longer used.\n\n"
        f"{migration.format_report()}"
    )


if __name__ == "__main__":
    main()
