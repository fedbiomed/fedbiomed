"""Rules every database revision follows (docs/developer/database-migrations.md)."""

import ast
from pathlib import Path

import pytest
from alembic.config import Config
from alembic.script import ScriptDirectory


@pytest.fixture
def revisions():
    """Revisions from the oldest to the latest; fails if the history has branches."""
    config = Config()
    config.set_main_option("script_location", "fedbiomed.common:migrations")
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
