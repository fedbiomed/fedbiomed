"""
A node whose database it can not use.
"""

import sqlite3
from contextlib import closing
from pathlib import Path

from helpers import run_node_cli


def test_node_does_not_start_with_a_database_newer_than_the_software(federation):
    """The database is left unchanged."""
    with federation.nodes(1) as (node,):
        path = Path(node.getpath("default", "db"))
        with closing(sqlite3.connect(path)) as connection, connection:
            connection.execute("UPDATE alembic_version SET version_num = '99.0'")
        before = path.read_bytes()

        result = run_node_cli(node, "start")

        assert result.returncode == 1
        assert "is at version 99.0" in result.stdout
        assert path.read_bytes() == before
