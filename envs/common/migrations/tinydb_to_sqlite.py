# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

# TODO: remove the TinyDB migration before v7.0
# This file, and the places marked with the same line: `common/config.py`, which runs
# it, `tests/test_tinydb_migration.py` and the test in `tests/test_config.py`

"""Migration of the TinyDB databases of Fed-BioMed v6.5 and before to SQLite.

Kept out of the package's code: a component loads this file and calls
`migrate_tinydb` each time it loads an existing configuration.
"""

import base64
import dataclasses
import fcntl
import json
import os
import shutil
import signal
import sqlite3
import threading
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Callable, Iterator

import psutil
from fedbiomed.common.constants import VAR_FOLDER_NAME, ErrorNumbers
from fedbiomed.common.db import DatabaseEntry, get_database, utc_iso
from fedbiomed.common.db_entries import CertificateEntry, SecaggEntry
from fedbiomed.common.db_migrations import upgrade_database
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
from fedbiomed.node.training_plan_security_manager import TrainingPlanSecurityManager
from sqlalchemy import func, inspect, select
from sqlalchemy.exc import SQLAlchemyError

# Folder a database is built in: a killed migration can leave one behind
BUILD_FOLDER_PREFIX = "tinydb_migration_"


def migrate_tinydb(config_path: str) -> None:
    """Migrates a component from its databases of Fed-BioMed v6.5 and before, once.

    Afterwards the configuration file names the SQLite database. Must run before
    anything reads the database path or opens the database, which creates it.

    Args:
        config_path: Path of the component's configuration file.

    Raises:
        FedbiomedError: If the migration fails, or the component is running. The
            component is then left as it was.
    """
    if not ComponentFiles(config_path).pending:
        return

    with open(config_path, "r+", encoding="UTF-8") as file:
        # One migration at a time. Released when the process ends, even killed
        fcntl.flock(file, fcntl.LOCK_EX)
        with _deferred_signals() as check_signals:
            # Read again: another process may have migrated the component meanwhile
            files = ComponentFiles(config_path)
            if files.pending:
                _migrate(files, check_signals)


class ComponentFiles:
    """The files of a component involved in its migration, as they are now."""

    def __init__(self, config_path: str):
        """Locates the files from the component's configuration."""
        self.config_path = Path(config_path)
        self.config = get_component_config(config_path)
        component = self.config["default"]
        self.component_id = component["id"]
        self.component_type = component["component"]
        # The configuration may name either file: what is migrated is what exists
        self.config_db = str(Path(component["db"]).with_suffix(".sqlite"))
        self.database = Path(os.path.abspath(self.config_path.parent / self.config_db))
        # The component's own database and, on a node, the one of its GUI
        candidates = [
            self.database.with_suffix(".json"),
            self.config_path.parents[1]
            / VAR_FOLDER_NAME
            / f"gui_db_{self.component_id}.json",
        ]
        self.sources = [path for path in candidates if path.is_file()]
        # Names of the TinyDB files once migrated, unless already taken
        self.renames = {
            source: old
            for source in self.sources
            if not (old := source.with_name(f"OLD_{source.name}")).exists()
        }

    @property
    def migrated(self) -> bool:
        """Whether the migration created the SQLite database."""
        if not self.database.is_file():
            return False
        with closing(sqlite3.connect(self.database)) as connection:
            # Set on the databases created by the migration
            return bool(connection.execute("PRAGMA user_version").fetchone()[0])

    @property
    def pending(self) -> bool:
        """Whether the migration has something to do, or to finish."""
        return (
            self.config["default"]["db"] != self.config_db
            or bool(self.renames)
            or (bool(self.sources) and not self.migrated)
        )


def _migrate(files: ComponentFiles, check_signals: Callable[[], None]) -> None:
    """Migrates a component, or finishes a migration killed after its database was built.

    The caller holds the lock.
    """
    for folder in files.database.parent.glob(f"{BUILD_FOLDER_PREFIX}*"):
        shutil.rmtree(folder)

    migration = None
    if files.sources and not files.migrated:
        audit = {
            "operation": "database_migration",
            "component_id": files.component_id,
            "sources": [str(path) for path in files.sources],
            "database": str(files.database),
        }
        names = ", ".join(map(str, files.sources))
        try:
            _check_ready(files)
            with _restored_on_failure(files):
                migration = _create_database(
                    files.database, files.sources, files.component_type, check_signals
                )
                check_signals()
                _switch_to_sqlite(files)
        except BaseException as e:
            logger.security_event(status="failure", **audit)
            # Not an error to convert: a clear one, or the end of the process
            if isinstance(e, FedbiomedError) or not isinstance(e, Exception):
                raise
            raise FedbiomedError(
                f"{ErrorNumbers.FB634.value}: Cannot migrate {names}: {e}"
            ) from e
        logger.security_event(status="success", **audit)
        # A warning, to show at the default log level
        logger.warning(
            f"Migration successful: {names} migrated into {files.database}\n\n"
            f"{migration.format_report()}"
        )
    else:
        _switch_to_sqlite(files)

    for source in files.sources:
        if source in files.renames:
            logger.warning(f"Old database {source} renamed to OLD_{source.name}")
        else:
            logger.warning(f"{source} not renamed: OLD_{source.name} already exists")
    for warning in migration.warnings if migration else ():
        logger.warning(warning)


def _switch_to_sqlite(files: ComponentFiles) -> None:
    """Sets the TinyDB files aside, and names the SQLite one in the configuration."""
    for source, old in files.renames.items():
        source.rename(old)
    if files.config["default"]["db"] != files.config_db:
        files.config["default"]["db"] = files.config_db
        with open(files.config_path, "w", encoding="UTF-8") as file:
            files.config.write(file)


@contextmanager
def _restored_on_failure(files: ComponentFiles) -> Iterator[None]:
    """Puts the component's files back as they were when the migration fails."""
    config_text = files.config_path.read_text(encoding="UTF-8")
    try:
        yield
    except BaseException:
        for source, old in files.renames.items():
            if old.exists():
                old.rename(source)
        files.database.unlink(missing_ok=True)
        if files.config_path.read_text(encoding="UTF-8") != config_text:
            files.config_path.write_text(config_text, encoding="UTF-8")
        raise


@contextmanager
def _deferred_signals() -> Iterator[Callable[[], None]]:
    """Holds back the signals that end the process, so that the migration is undone.

    Yields a function to call between two steps, which raises if one was received.
    Raised within a query, it would be taken for a database error: a skipped row.
    One received too late to undo the migration ends the process once finished.
    """
    received = []

    def check_signals() -> None:
        if received:
            if received[0] == signal.SIGINT:
                raise KeyboardInterrupt
            raise SystemExit(128 + received[0])

    handlers = {}
    # Handlers can only be set there
    if threading.current_thread() is threading.main_thread():
        # Leaves the application's own handlers, and signals ignored by `nohup`
        handlers = {
            number: handler
            for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
            if (handler := signal.getsignal(number))
            in (signal.SIG_DFL, signal.default_int_handler)
        }
    try:
        for number in handlers:
            signal.signal(number, lambda number, _frame: received.append(number))
        yield check_signals
    finally:
        for number, handler in handlers.items():
            signal.signal(number, handler)
    check_signals()


def _check_ready(files: ComponentFiles) -> None:
    """Checks that the migration can start.

    Raises:
        FedbiomedError: the component is running, or has another SQLite database.
    """
    if processes := _processes_using(files.sources):
        running = ", ".join(f"{name} (PID {pid})" for pid, name in processes.items())
        # `fedbiomed node stop` would run the migration too, and end here as well
        raise FedbiomedError(
            f"{ErrorNumbers.FB634.value}: The databases of {files.component_id} must "
            f"be migrated, but it is still running: {running}. Stop it first, for "
            f"example with `kill {' '.join(map(str, processes))}`, then try again. "
            "Nothing was migrated."
        )
    if files.database.exists():
        raise FedbiomedError(
            f"{ErrorNumbers.FB634.value}: {files.database} already exists. Move it "
            "away to migrate the old databases."
        )


def _processes_using(paths: list[Path]) -> dict[int, str]:
    """Names, by PID, of the processes with one of `paths` open.

    TinyDB keeps its file open: this finds every process of the older version,
    except those in another container or of another user.
    """
    targets = {os.path.realpath(path) for path in paths}
    processes = {}
    for process in psutil.process_iter():
        try:
            if targets.isdisjoint(file.path for file in process.open_files()):
                continue
            command = process.cmdline()
            if "fedbiomed.node.node_pm" in command:
                name = "node"
            elif any("fedbiomed_gui" in part for part in command):
                name = "GUI"
            else:
                name = process.name()
            processes[process.pid] = name
            # The GUI server starts another worker when only its worker is stopped
            parent = process.parent()
            if parent and parent.cmdline() == command:
                processes[parent.pid] = name
        except psutil.Error:
            # Ended meanwhile, or not accessible
            continue
    # Nodes first
    return dict(sorted(processes.items(), key=lambda item: item[1] != "node"))


def _create_database(
    database: Path,
    sources: list[Path],
    component_type: str,
    check_signals: Callable[[], None],
) -> "TinyDBMigration":
    """Creates the SQLite `database` from the TinyDB files."""
    tables = {}
    for source in sources:
        for table, rows in TinyDBMigration.read_tinydb(source).items():
            tables.setdefault(table, []).extend(rows)

    # Built aside, so that an interrupted migration leaves no database behind
    with TemporaryDirectory(dir=database.parent, prefix=BUILD_FOLDER_PREFIX) as folder:
        building = os.path.join(folder, database.name)
        migration = TinyDBMigration(building, component_type, check_signals)
        migration.migrate(tables)
        migration.close()
        with closing(sqlite3.connect(building)) as connection:
            connection.execute("PRAGMA user_version = 1")
        os.replace(building, database)
    return migration


@dataclasses.dataclass
class TableReport:
    """What the migration did with the rows of one TinyDB table."""

    read: int = 0
    migrated: int = 0
    skipped: list[str] = dataclasses.field(default_factory=list)
    dropped_fields: set[str] = dataclasses.field(default_factory=set)
    warnings: list[str] = dataclasses.field(default_factory=list)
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

    def __init__(
        self, db_path: str, component_type: str, check_signals: Callable[[], None]
    ):
        """Migration into the SQLite database of the component at `db_path`.

        Args:
            db_path: Path of the SQLite database.
            component_type: Type of the component, `NODE` or `RESEARCHER`.
            check_signals: Called before each row, raises to stop the migration.
        """
        # Its own event names the final file, not this one built aside
        upgrade_database(db_path, component_type, audit=False)
        self._database = get_database(db_path)
        self._check_signals = check_signals
        self.report: dict[str, TableReport] = {}

    @property
    def warnings(self) -> list[str]:
        """What the operator has to check on the migrated rows."""
        return [text for report in self.report.values() for text in report.warnings]

    def close(self) -> None:
        """Closes the database, whose file can then be moved."""
        with self._database.transaction() as session:
            engine = session.get_bind()
        engine.dispose()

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

        for table, reason in self.DROPPED_TABLES.items():
            if table in tables:
                self.report[table] = TableReport(
                    read=len(tables.pop(table)), note=f"not migrated: {reason}"
                )

        # From a TinyDB table, by name, to the SQLite table of a model
        self._copy(tables, "Dlbs", DlbEntry, self._wrap_dlb)
        dlp_ids = self._copy(tables, "Dlps", DlpEntry)
        dataset_ids = self._copy(
            tables, "Datasets", DatasetEntry, partial(self._dataset, dlp_ids)
        )
        self._migrate_dynamic_datasets(tables, dataset_ids)
        self._drop_default_plans(tables)
        self._copy(tables, "TrainingPlans", TrainingPlanEntry, self._training_plan)
        self._copy(tables, "ChannelManager", ChannelEntry, self._channel)
        self._copy(tables, "Node_states", NodeStateEntry, self._node_state)
        self._rename_party_ids(tables)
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
            lines.extend(f"    warning: {warning}" for warning in report.warnings)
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
        self._check_signals()
        try:
            values = convert(dict(row)) if convert else row
        except (FedbiomedError, TypeError, ValueError) as e:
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

    def _drop_default_plans(self, tables: dict[str, list[Any]]) -> None:
        """Leaves out the default training plans, which nodes no longer provide."""
        plans = tables.get("TrainingPlans", [])
        kept = [
            row
            for row in plans
            if not isinstance(row, dict) or row.get("training_plan_type") != "default"
        ]
        if dropped := len(plans) - len(kept):
            tables["TrainingPlans"] = kept
            self.report["TrainingPlans"] = TableReport(
                read=dropped,
                note=f"{dropped} default training plans not migrated: "
                "no longer provided",
            )

    def _dataset(self, dlp_ids: set, row: dict) -> dict:
        """Dataset without its data loading plan when that is not in `dlp_ids`.

        Before SQLite, a plan could be deleted while a dataset used it.
        """
        dlp_id = row.get("dlp_id")
        if dlp_id is not None and dlp_id not in dlp_ids:
            del row["dlp_id"]
            self.report["Datasets"].warnings.append(
                f"Dataset {row.get('name')} ({row.get('dataset_id')}) lost its data "
                f"loading plan {dlp_id}, which no longer exists. Check the dataset "
                "before training on it."
            )
        return row

    def _rename_party_ids(self, tables: dict[str, list[Any]]) -> None:
        """Certificates name their component `component_id`: `party_id` before v6.5.

        v6.5 ignored the older certificates: one registered since replaces them.
        """
        rows = [row for row in tables.get("Certificates", []) if isinstance(row, dict)]
        older = [row for row in rows if "party_id" in row]
        registered = [row["component_id"] for row in rows if "component_id" in row]
        replaced = 0
        for row in older:
            row["component_id"] = row.pop("party_id")
            if row["component_id"] in registered:
                tables["Certificates"].remove(row)
                replaced += 1
        if replaced:
            self.report["Certificates"] = TableReport(
                read=replaced,
                note=f"{replaced} certificates not migrated: replaced by a newer one "
                "of the same component",
            )

    @classmethod
    def _training_plan(cls, row: dict) -> dict:
        """Dates from local time to UTC, unknown formats kept, and hash of the
        algorithm in use: the approval status holds for the same source code."""
        for date in ("date_registered", "date_last_action") & row.keys():
            try:
                row[date] = utc_iso(
                    datetime.strptime(row[date], cls.TRAINING_PLAN_DATE_FORMAT)
                )
            except (TypeError, ValueError):
                pass
        manager = TrainingPlanSecurityManager
        if row.get("algorithm") != manager._HASHING_ALGORITHM:
            # The class stands for an instance, which would need a node
            row["hash"], row["algorithm"], _ = manager._create_hash(
                manager, row.get("training_plan"), from_string=True
            )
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
