"""Database upgrades, and the rules of docs/developer/database-migrations.md."""

import ast
import shutil
import sqlite3
import stat
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from unittest.mock import MagicMock

import fedbiomed.cli
import pytest
from alembic.config import Config
from alembic.script import ScriptDirectory
from fedbiomed.common import db_migrations
from fedbiomed.common.db_migrations import upgrade_database
from fedbiomed.common.exceptions import FedbiomedError, FedbiomedVersionError
from fedbiomed.node.cli import NodeCLI
from fedbiomed.researcher.cli import ResearcherCLI

ADD_COLUMN = 'op.add_column("Jobs", sa.Column("extra", sa.String()))'
REBUILD_JOBS = """with op.batch_alter_table("Jobs", recreate="always") as batch:
        batch.add_column(sa.Column("extra", sa.String()))"""


# Revisions of the software


@pytest.fixture
def revisions():
    """Revisions from the oldest to the latest; fails if the history has branches."""
    config = Config()
    config.set_main_option("script_location", db_migrations.SCRIPT_LOCATION)
    return list(ScriptDirectory.from_config(config).walk_revisions())[::-1]


def test_versions_follow_each_other(revisions):
    """Each version is the next minor or the next major of the previous one."""
    versions = [tuple(map(int, r.revision.split("."))) for r in revisions]

    assert versions[0] == (1, 0)
    for (major, minor), version in zip(versions, versions[1:], strict=False):
        assert version in {(major, minor + 1), (major + 1, 0)}


def test_history_is_single(revisions):
    assert [r.down_revision for r in revisions] == [
        None,
        *(r.revision for r in revisions[:-1]),
    ]


def test_revisions_do_not_import_the_models(revisions):
    """Models keep changing, while a revision must always do the same."""
    for revision in revisions:
        imported = set()
        for node in ast.walk(ast.parse(Path(revision.path).read_text())):
            if isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imported.add(node.module)
        assert not [name for name in imported if name.startswith("fedbiomed")]


# Upgrades, with revisions of the tests added after the first one


@pytest.fixture
def add_revision(tmp_path, monkeypatch):
    """Adds a revision to a copy of the migrations holding the first version only."""
    source = Path(db_migrations.__file__).parent / "migrations"
    folder = tmp_path / "migrations"
    (folder / "versions").mkdir(parents=True)
    shutil.copy(source / "env.py", folder)
    shutil.copy(next(source.glob("versions/1.0_*.py")), folder / "versions")
    monkeypatch.setattr(db_migrations, "SCRIPT_LOCATION", str(folder))
    versions = ["1.0"]

    def add(version, body="pass"):
        (folder / "versions" / f"{version}.py").write_text(
            "import sqlalchemy as sa\nfrom alembic import op\n"
            f"revision = {version!r}\ndown_revision = {versions[-1]!r}\n"
            f"def upgrade():\n    {body}\n"
        )
        versions.append(version)

    return add


@pytest.fixture
def db_path(tmp_path, add_revision):
    """Database at the first version, holding a job and its event."""
    path = tmp_path / "db.sqlite"
    upgrade_database(str(path))
    _execute(
        path,
        "INSERT INTO Jobs (job_id, kind, queue, status, created_at, job_version) "
        "VALUES ('job_1', 'k', 'q', 'QUEUED', 'now', '1')",
    )
    _execute(
        path,
        "INSERT INTO JobEvents (topic, job_id, created_at) VALUES ('t', 'job_1', 'now')",
    )
    return str(path)


@pytest.fixture
def events(monkeypatch):
    """Security events written."""
    written = []
    monkeypatch.setattr(
        db_migrations.logger, "security_event", lambda **fields: written.append(fields)
    )
    return written


def _execute(path, sql):
    with closing(sqlite3.connect(path)) as connection, connection:
        return connection.execute(sql).fetchall()


def _version(path):
    return _execute(path, "SELECT version_num FROM alembic_version")[0][0]


def _columns(path, table):
    return [column[1] for column in _execute(path, f"PRAGMA table_info({table})")]


def _dump(path):
    """Whole content of the database: tables and rows."""
    with closing(sqlite3.connect(path)) as connection:
        return list(connection.iterdump())


def _backups(path):
    return sorted(p.name for p in Path(path).parent.glob("*.bak*"))


def test_new_database_is_created_at_the_latest_version(tmp_path, add_revision):
    """Major versions included: there is nothing to lose."""
    add_revision("1.1", ADD_COLUMN)
    add_revision("2.0")
    path = tmp_path / "new.sqlite"

    upgrade_database(str(path))

    assert _version(path) == "2.0"
    assert "extra" in _columns(path, "Jobs")
    assert _backups(path) == []


def test_database_at_the_latest_version_is_left_alone(db_path, events):
    before = _dump(db_path)

    upgrade_database(db_path)

    assert _dump(db_path) == before
    assert _backups(db_path) == []
    assert events == []


def test_minor_versions_are_applied_in_order(db_path, add_revision, events):
    add_revision("1.1", ADD_COLUMN)
    add_revision("1.2", "op.execute(\"UPDATE Jobs SET extra = 'filled'\")")

    upgrade_database(db_path)

    assert _version(db_path) == "1.2"
    assert _execute(db_path, "SELECT job_id, extra FROM Jobs") == [("job_1", "filled")]
    assert events == [
        {
            "operation": "database_migration",
            "status": "success",
            "database": db_path,
            "from_version": "1.0",
            "to_version": "1.2",
        }
    ]


def test_rebuilding_a_table_keeps_the_rows_referring_to_it(db_path, add_revision):
    """With foreign keys on, SQLite would delete the events of the jobs."""
    add_revision("1.1", REBUILD_JOBS)

    upgrade_database(db_path)

    assert _execute(db_path, "SELECT job_id FROM JobEvents") == [("job_1",)]


def test_rebuilding_a_table_keeps_its_constraints(db_path, add_revision):
    """They would be lost without a name."""
    add_revision("1.1", REBUILD_JOBS)

    upgrade_database(db_path)

    with pytest.raises(sqlite3.IntegrityError, match="ck_Jobs_status"):
        _execute(db_path, "UPDATE Jobs SET status = 'unknown'")


def test_major_version_waits_for_the_operator(db_path, add_revision, events):
    """The minor versions before it wait too."""
    add_revision("1.1", ADD_COLUMN)
    add_revision("2.0")
    before = _dump(db_path)

    with pytest.raises(FedbiomedError, match="FB634.*1.0.*2.0.*`database upgrade`"):
        upgrade_database(db_path)

    assert _dump(db_path) == before
    assert _backups(db_path) == []

    upgrade_database(db_path, allow_major=True)

    assert _version(db_path) == "2.0"


def test_database_newer_than_the_software_is_refused(db_path):
    _execute(db_path, "UPDATE alembic_version SET version_num = '1.7'")
    before = _dump(db_path)

    with pytest.raises(FedbiomedError, match="FB634.*version 1.7.*up to 1.0"):
        upgrade_database(db_path, allow_major=True)

    assert _dump(db_path) == before


@pytest.mark.parametrize(
    "failing",
    [
        "raise RuntimeError('stopped')",
        "op.execute('UPDATE Jobs SET kind = NULL')",
        # Leaves an event of a job that no longer exists
        "op.execute('DELETE FROM Jobs')",
    ],
    ids=["error", "constraint", "foreign key"],
)
def test_failed_upgrade_changes_nothing(db_path, add_revision, events, failing):
    add_revision("1.1", REBUILD_JOBS)
    add_revision("1.2", failing)
    before = _dump(db_path)

    with pytest.raises(FedbiomedError, match="FB634.*version 1.2.*left unchanged"):
        upgrade_database(db_path)

    assert _dump(db_path) == before
    assert [event["status"] for event in events] == ["failure"]


def test_upgrade_that_cannot_be_saved_changes_nothing(db_path, add_revision, events):
    """Another program is reading the file."""
    # Does not wait for the reader
    add_revision("1.1", "op.execute('PRAGMA busy_timeout = 0'); " + ADD_COLUMN)
    before = _dump(db_path)

    with closing(sqlite3.connect(db_path, isolation_level=None)) as reader:
        reader.execute("BEGIN")
        reader.execute("SELECT * FROM Jobs").fetchall()
        with pytest.raises(FedbiomedError, match="left unchanged.*database is locked"):
            upgrade_database(db_path)

    assert _dump(db_path) == before
    assert [event["status"] for event in events] == ["failure"]


def test_failed_upgrade_does_not_reveal_row_values(db_path, add_revision, events):
    add_revision(
        "1.1",
        "op.get_bind().execute(sa.text('UPDATE Jobs SET kind = NULL, error = :e'), "
        "{'e': 'patient-value'})",
    )

    with pytest.raises(FedbiomedError) as error:
        upgrade_database(db_path)

    assert "patient-value" not in f"{error.value} {error.value.__cause__} {events}"


def test_failed_backup_stops_the_upgrade(db_path, add_revision, monkeypatch):
    add_revision("1.1", ADD_COLUMN)

    def no_space(*_args):
        raise OSError("No space left on device")

    monkeypatch.setattr(db_migrations.os, "replace", no_space)

    with pytest.raises(FedbiomedError, match="No space left"):
        upgrade_database(db_path)

    assert _version(db_path) == "1.0"


def test_backup_restores_the_previous_version(db_path, add_revision):
    add_revision("1.1", ADD_COLUMN)
    before = _dump(db_path)

    upgrade_database(db_path)

    backup = Path(f"{db_path}.v1.0.bak")
    assert _dump(backup) == before
    # Holds keys and password hashes
    assert stat.S_IMODE(backup.stat().st_mode) == 0o600


def test_only_the_latest_backup_is_kept(db_path, add_revision):
    add_revision("1.1", ADD_COLUMN)
    upgrade_database(db_path)
    add_revision("1.2")

    upgrade_database(db_path)

    assert _backups(db_path) == ["db.sqlite.v1.1.bak"]


def test_database_without_version_is_refused(db_path):
    _execute(db_path, "DROP TABLE alembic_version")
    before = _dump(db_path)

    with pytest.raises(FedbiomedVersionError, match="FB634.*records no version"):
        upgrade_database(db_path, allow_major=True)

    assert _dump(db_path) == before


def test_processes_starting_together_upgrade_once(db_path, add_revision):
    """The node and the GUI may start at the same time."""
    add_revision("1.1", ADD_COLUMN)
    add_revision("1.2", "op.execute(\"UPDATE Jobs SET kind = kind || '+'\")")
    script = (
        "import sys\n"
        "from fedbiomed.common import db_migrations\n"
        "db_migrations.SCRIPT_LOCATION = sys.argv[1]\n"
        "print('ready', flush=True)\n"
        "db_migrations.upgrade_database(sys.argv[2])\n"
    )
    command = [sys.executable, "-c", script, db_migrations.SCRIPT_LOCATION, db_path]

    with closing(sqlite3.connect(db_path, isolation_level=None)) as holder:
        # Holds them all at the lock, to release them at once
        holder.execute("BEGIN IMMEDIATE")
        processes = [
            subprocess.Popen(
                command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
            )
            for _ in range(3)
        ]
        for process in processes:
            while "ready" not in (line := process.stdout.readline()):
                assert line, process.stderr.read()
        holder.execute("COMMIT")

    for process in processes:
        _, errors = process.communicate(timeout=60)
        assert process.returncode == 0, errors
    assert _version(db_path) == "1.2"
    assert _execute(db_path, "SELECT kind FROM Jobs") == [("k+",)]


# Commands of the operator


@pytest.fixture
def config(tmp_path, db_path):
    """Configuration of a component using the database."""
    config = MagicMock(root=str(tmp_path))
    config.get.return_value = "component-id"
    config.getpath.return_value = db_path
    return config


@pytest.fixture(params=[NodeCLI, ResearcherCLI], ids=["node", "researcher"])
def run_command(request, config):
    """Runs a command of the component."""
    cli = request.param()
    cli.config = config
    return lambda *argv: cli.parse_args(list(argv))


@pytest.fixture
def answer(monkeypatch):
    """Answers the confirmation; without an answer, asking fails."""

    def give(text):
        monkeypatch.setattr("builtins.input", lambda _question: text)

    monkeypatch.setattr("builtins.input", MagicMock(side_effect=AssertionError))
    return give


def test_status_of_a_database_up_to_date(run_command, capsys):
    run_command("database", "status")

    assert "up to date" in capsys.readouterr().out


def test_status_shows_the_minor_versions_to_apply(
    db_path, add_revision, run_command, capsys
):
    add_revision("1.1", ADD_COLUMN)
    before = _dump(db_path)

    run_command("database", "status")

    output = capsys.readouterr().out
    assert "1.1" in output
    assert "upgraded when the component starts" in output
    assert _dump(db_path) == before


def test_status_fails_when_a_major_upgrade_is_needed(add_revision, run_command, capsys):
    """So that a script can tell that the component would not start."""
    add_revision("2.0")

    with pytest.raises(SystemExit) as stopped:
        run_command("database", "status")

    assert stopped.value.code == 1
    assert "`database upgrade`" in capsys.readouterr().out


@pytest.mark.parametrize("command", ["status", "upgrade"])
def test_missing_database_is_not_created_by_the_commands(
    tmp_path, config, run_command, command
):
    path = tmp_path / "missing.sqlite"
    config.getpath.return_value = str(path)

    run_command("database", command)

    assert not path.exists()


@pytest.mark.parametrize("option, text", [([], "y"), (["-y"], None)])
def test_upgrade_applies_major_versions(
    db_path, add_revision, run_command, answer, option, text
):
    """Once confirmed, or without asking with `-y`."""
    add_revision("1.1", ADD_COLUMN)
    add_revision("2.0")
    if text:
        answer(text)

    run_command(*option, "database", "upgrade")

    assert _version(db_path) == "2.0"
    assert _backups(db_path) == ["db.sqlite.v1.0.bak"]


def test_upgrade_not_confirmed_changes_nothing(
    db_path, add_revision, run_command, answer
):
    add_revision("2.0")
    answer("")

    with pytest.raises(SystemExit):
        run_command("database", "upgrade")

    assert _version(db_path) == "1.0"


def test_failed_upgrade_command_shows_the_reason(
    db_path, add_revision, run_command, capsys
):
    add_revision("2.0", "raise RuntimeError('stopped')")

    with pytest.raises(SystemExit) as stopped:
        run_command("-y", "database", "upgrade")

    assert stopped.value.code == 1
    assert "left unchanged: stopped" in capsys.readouterr().out
    assert _version(db_path) == "1.0"


def test_upgrade_is_refused_while_the_node_runs(
    db_path, add_revision, config, monkeypatch, capsys
):
    add_revision("2.0")
    monkeypatch.setattr("fedbiomed.node.cli.is_node_running", lambda _root: True)
    cli = NodeCLI()
    cli.config = config

    with pytest.raises(SystemExit):
        cli.parse_args(["-y", "database", "upgrade"])

    assert "is running" in capsys.readouterr().out
    assert _version(db_path) == "1.0"


@pytest.fixture
def run_from_shell(tmp_path, config, monkeypatch):
    """Runs a node command from the `fedbiomed` entry point."""
    monkeypatch.setattr(
        "fedbiomed.node.cli.node_component.initiate", lambda root: config
    )
    monkeypatch.setenv("FBM_NODE_COMPONENT_ROOT", "")
    monkeypatch.setenv("FEDBIOMED_ACTIVE_NODE_ID", "")

    def run(*argv):
        monkeypatch.setattr(
            sys, "argv", ["fedbiomed", "node", "-p", str(tmp_path), *argv]
        )
        fedbiomed.cli.run()

    return run


def test_command_refused_by_the_database_shows_what_to_do(
    add_revision, run_from_shell, capsys
):
    add_revision("2.0")

    with pytest.raises(SystemExit) as stopped:
        run_from_shell("dataset", "list")

    assert stopped.value.code == 1
    assert "`database upgrade`" in capsys.readouterr().out


@pytest.mark.parametrize("argv", [("database", "status"), ("dataset", "list")])
def test_command_on_an_unreadable_database_shows_the_reason(
    db_path, run_from_shell, capsys, argv
):
    """A message instead of a traceback."""
    Path(db_path).write_bytes(b"not a database" * 100)

    with pytest.raises(SystemExit) as stopped:
        run_from_shell(*argv)

    assert stopped.value.code == 1
    assert "FB634: Database error: file is not a database" in capsys.readouterr().out
