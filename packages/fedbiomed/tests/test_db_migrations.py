"""Database upgrades, and the rules of docs/developer/database-migrations.md."""

import ast
import shutil
import sqlite3
import stat
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import fedbiomed.cli
import fedbiomed.node
import fedbiomed.researcher
import pytest
from alembic.script import ScriptDirectory
from fedbiomed.common import db_migrations
from fedbiomed.common.config import Config
from fedbiomed.common.db_migrations import upgrade_database
from fedbiomed.common.exceptions import FedbiomedError, FedbiomedVersionError
from fedbiomed.node.config import NodeComponent

ADD_COLUMN = 'op.add_column("Jobs", sa.Column("extra", sa.String()))'
REBUILD_JOBS = """with op.batch_alter_table("Jobs", recreate="always") as batch:
        batch.add_column(sa.Column("extra", sa.String()))"""


# Revisions of the software


@pytest.fixture(params=["NODE", "RESEARCHER"])
def revisions(request):
    """Revisions from the oldest to the latest; fails if the history has branches."""
    config = db_migrations._alembic_config(request.param)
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


@pytest.mark.parametrize("package", [fedbiomed.node, fedbiomed.researcher])
def test_each_version_is_in_one_file(package):
    """Alembic would ignore one of two files with the same version."""
    folder = Path(package.__file__).parent / "migrations" / "versions"
    versions = [
        ast.literal_eval(node.value)
        for path in folder.glob("*.py")
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "revision"
    ]

    assert versions and len(versions) == len(set(versions)), versions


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
    """Adds a revision to a copy of the revisions holding the first version only.

    Both types of component start from the first version of the node.
    """
    source = Path(fedbiomed.node.__file__).parent / "migrations" / "versions"
    first = next(source.glob("1.0_*.py"))
    folders = {name: tmp_path / "versions" / name for name in ("NODE", "RESEARCHER")}
    for component, folder in folders.items():
        folder.mkdir(parents=True)
        shutil.copy(first, folder)
        monkeypatch.setitem(db_migrations.VERSION_LOCATIONS, component, str(folder))
    versions = ["1.0"]

    def add(version, body="pass", components=("NODE", "RESEARCHER")):
        for component in components:
            (folders[component] / f"{version}.py").write_text(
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
    upgrade_database(str(path), "NODE")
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


def _write_revision(version, down_revision):
    """Adds a node revision to those of `add_revision`, out of its history."""
    folder = Path(db_migrations.VERSION_LOCATIONS["NODE"])
    (folder / f"{version}_other.py").write_text(
        f"revision = {version!r}\ndown_revision = {down_revision!r}\n"
        "def upgrade():\n    pass\n"
    )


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
    add_revision("1.1", ADD_COLUMN)
    path = tmp_path / "new.sqlite"

    upgrade_database(str(path), "NODE")

    assert _version(path) == "1.1"
    assert "extra" in _columns(path, "Jobs")
    assert _backups(path) == []


def test_database_built_for_a_caller_writes_no_event(tmp_path, add_revision, events):
    """The caller writes its own."""
    upgrade_database(str(tmp_path / "new.sqlite"), "NODE", audit=False)

    assert events == []


def test_database_at_the_latest_version_is_left_alone(db_path, events):
    before = _dump(db_path)

    upgrade_database(db_path, "NODE")

    assert _dump(db_path) == before
    assert _backups(db_path) == []
    assert events == []


def test_versions_are_applied_in_order(db_path, add_revision, events):
    """Minor and major ones alike."""
    add_revision("1.1", ADD_COLUMN)
    add_revision("2.0", "op.execute(\"UPDATE Jobs SET extra = 'filled'\")")

    upgrade_database(db_path, "NODE")

    assert _version(db_path) == "2.0"
    assert _execute(db_path, "SELECT job_id, extra FROM Jobs") == [("job_1", "filled")]
    assert events == [
        {
            "operation": "database_migration",
            "status": "success",
            "database": db_path,
            "from_version": "1.0",
            "to_version": "2.0",
        }
    ]


def test_rebuilding_a_table_keeps_the_rows_referring_to_it(db_path, add_revision):
    """With foreign keys on, SQLite would delete the events of the jobs."""
    add_revision("1.1", REBUILD_JOBS)

    upgrade_database(db_path, "NODE")

    assert _execute(db_path, "SELECT job_id FROM JobEvents") == [("job_1",)]


def test_rebuilding_a_table_keeps_its_constraints(db_path, add_revision):
    """They would be lost without a name."""
    add_revision("1.1", REBUILD_JOBS)

    upgrade_database(db_path, "NODE")

    with pytest.raises(sqlite3.IntegrityError, match="ck_Jobs_status"):
        _execute(db_path, "UPDATE Jobs SET status = 'unknown'")


def test_version_of_the_node_does_not_concern_the_researcher(tmp_path, add_revision):
    path = str(tmp_path / "researcher.sqlite")
    upgrade_database(path, "RESEARCHER")
    add_revision("2.0", components=("NODE",))

    upgrade_database(path, "RESEARCHER")

    assert _version(path) == "1.0"


def test_database_newer_than_the_software_is_refused(db_path):
    _execute(db_path, "UPDATE alembic_version SET version_num = '1.7'")
    before = _dump(db_path)

    with pytest.raises(FedbiomedError, match="FB634.*version 1.7.*up to 1.0"):
        upgrade_database(db_path, "NODE")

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

    with pytest.raises(
        FedbiomedError, match="FB634.*version 1.2.*left unchanged"
    ) as error:
        upgrade_database(db_path, "NODE")

    assert str(error.value).count("FB634") == 1
    assert _dump(db_path) == before
    assert [event["status"] for event in events] == ["failure"]


@pytest.mark.parametrize(
    "version, down_revision, reason",
    [
        ("1.1", "1.0", "Revision 1.1 is present more than once"),
        ("2.0", "1.0", "several latest versions: 1.1, 2.0"),
    ],
    ids=["same version", "several latest"],
)
def test_revisions_out_of_a_single_history_are_refused(
    db_path, add_revision, events, version, down_revision, reason
):
    """As left by two pull requests that each added a version."""
    add_revision("1.1", ADD_COLUMN)
    _write_revision(version, down_revision)
    before = _dump(db_path)

    with pytest.raises(FedbiomedError, match=f"FB634.*{reason}"):
        upgrade_database(db_path, "NODE")

    assert _dump(db_path) == before
    assert events == []


def test_upgrade_that_cannot_be_saved_changes_nothing(db_path, add_revision, events):
    """Another program is reading the file."""
    # Does not wait for the reader
    add_revision("1.1", "op.execute('PRAGMA busy_timeout = 0'); " + ADD_COLUMN)
    before = _dump(db_path)

    with closing(sqlite3.connect(db_path, isolation_level=None)) as reader:
        reader.execute("BEGIN")
        reader.execute("SELECT * FROM Jobs").fetchall()
        with pytest.raises(FedbiomedError, match="left unchanged.*database is locked"):
            upgrade_database(db_path, "NODE")

    assert _dump(db_path) == before
    assert [event["status"] for event in events] == ["failure"]


def test_failed_upgrade_does_not_reveal_row_values(db_path, add_revision, events):
    add_revision(
        "1.1",
        "op.get_bind().execute(sa.text('UPDATE Jobs SET kind = NULL, error = :e'), "
        "{'e': 'patient-value'})",
    )

    with pytest.raises(FedbiomedError) as error:
        upgrade_database(db_path, "NODE")

    assert "patient-value" not in f"{error.value} {error.value.__cause__} {events}"


def test_failed_backup_stops_the_upgrade(db_path, add_revision, monkeypatch):
    add_revision("1.1", ADD_COLUMN)

    def no_space(*_args):
        raise OSError("No space left on device")

    monkeypatch.setattr(db_migrations.os, "replace", no_space)

    with pytest.raises(FedbiomedError, match="No space left"):
        upgrade_database(db_path, "NODE")

    assert _version(db_path) == "1.0"


def test_backup_restores_the_previous_version(db_path, add_revision):
    add_revision("1.1", ADD_COLUMN)
    before = _dump(db_path)

    upgrade_database(db_path, "NODE")

    backup = Path(f"{db_path}.v1.0.bak")
    assert _dump(backup) == before
    # Holds keys and password hashes
    assert stat.S_IMODE(backup.stat().st_mode) == 0o600


def test_only_the_latest_backup_is_kept(db_path, add_revision):
    add_revision("1.1", ADD_COLUMN)
    upgrade_database(db_path, "NODE")
    add_revision("1.2")

    upgrade_database(db_path, "NODE")

    assert _backups(db_path) == ["db.sqlite.v1.1.bak"]


def test_database_without_version_is_refused(db_path):
    _execute(db_path, "DROP TABLE alembic_version")
    before = _dump(db_path)

    with pytest.raises(FedbiomedVersionError, match="FB634.*records no version"):
        upgrade_database(db_path, "NODE")

    assert _dump(db_path) == before


def test_processes_starting_together_upgrade_once(db_path, add_revision):
    """The node and the GUI may start at the same time."""
    add_revision("1.1", ADD_COLUMN)
    add_revision("1.2", "op.execute(\"UPDATE Jobs SET kind = kind || '+'\")")
    script = (
        "import sys\n"
        "from fedbiomed.common import db_migrations\n"
        "db_migrations.VERSION_LOCATIONS['NODE'] = sys.argv[1]\n"
        "print('ready', flush=True)\n"
        "db_migrations.upgrade_database(sys.argv[2], 'NODE')\n"
    )
    versions = db_migrations.VERSION_LOCATIONS["NODE"]
    command = [sys.executable, "-c", script, versions, db_path]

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


# What the operator sees


@pytest.mark.parametrize(
    "damage, reason",
    [
        (
            lambda path: _execute(
                path, "UPDATE alembic_version SET version_num = '9.0'"
            ),
            "is at version 9.0",
        ),
        (
            lambda path: Path(path).write_bytes(b"not a database" * 100),
            "file is not a database",
        ),
    ],
    ids=["newer", "unreadable"],
)
def test_command_on_an_unusable_database_shows_the_reason(
    tmp_path, monkeypatch, capsys, damage, reason
):
    """A message instead of a traceback."""
    monkeypatch.setattr(Config, "vars", dict(Config.vars))
    monkeypatch.setenv("FBM_NODE_COMPONENT_ROOT", "")
    monkeypatch.setenv("FEDBIOMED_ACTIVE_NODE_ID", "")
    root = str(tmp_path / "node")
    damage(NodeComponent().initiate(root).getpath("default", "db"))
    monkeypatch.setattr(
        sys, "argv", ["fedbiomed", "node", "-p", root, "dataset", "list"]
    )

    with pytest.raises(SystemExit) as stopped:
        fedbiomed.cli.run()

    assert stopped.value.code == 1
    assert reason in capsys.readouterr().out
