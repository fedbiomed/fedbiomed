import base64
import sqlite3
from datetime import datetime

import pytest
from fedbiomed.common.db_migrations.tinydb_to_sqlite import TinyDBMigration
from fedbiomed.common.exceptions import FedbiomedError
from fedbiomed.node.db_entries import utc_iso


def query(db_path: str, sql: str) -> list[tuple]:
    with sqlite3.connect(db_path) as connection:
        return connection.execute(sql).fetchall()


def dynamic(dataset_id: str, parent: str) -> dict:
    return {
        "dataset_id": dataset_id,
        "path": "/d",
        "researcher_id": "r",
        "experiment_id": "e",
        "processing_id": "p",
        "parent_dataset_id": parent,
    }


def user(user_id: str, email: str, creation_date: str, **fields) -> dict:
    return {
        "user_id": user_id,
        "user_email": email,
        "password_hash": "hash",
        "user_name": "n",
        "user_surname": "s",
        "user_role": 2,
        "creation_date": creation_date,
        **fields,
    }


def test_migrates_node_and_gui_tables(node_db_path):
    """Rows of a v6.5 node and its GUI are converted, invalid ones skipped and reported.

    Covers: dlb wrapped, dataset parents split by kind and ordered, training plan
    and GUI dates to UTC, channel key decoded, node state fields nested under
    `state_entries`, connection history kept once,
    process state and unknown tables reported, failing rows skipped.
    """
    tables = {
        "_default": [],
        "Dlbs": [{"dlb_id": "dlb_1", "loading_block_class": "C", "map": {}}],
        "Dlps": [
            {
                "dlp_id": "dlp_1",
                "dlp_name": "my plan",
                "target_dataset_type": "medical-folder",
                "loading_blocks": {"k": "dlb_1"},
                "key_paths": {},
            }
        ],
        "Datasets": [
            {
                "dataset_id": dataset_id,
                "name": dataset_id,
                "data_type": "csv",
                "tags": [dataset_id],
                "description": "",
                "path": "/p",
                "shape": [1],
                "dtypes": {},
                "dlp_id": dlp_id,
            }
            for dataset_id, dlp_id in (("ds_1", "dlp_1"), ("ds_bad", "missing"))
        ],
        "DynamicDatasets": [
            dynamic("dyn_2", "dyn_1"),
            dynamic("dyn_1", "ds_1"),
            dynamic("dyn_orphan", "ds_bad"),
        ],
        "TrainingPlans": [
            {
                "training_plan_id": "tp_1",
                "name": "tp",
                "description": "",
                "hash": "h",
                "algorithm": "SHA256",
                "training_plan": "src",
                "training_plan_type": "registered",
                "training_plan_status": "Approved",
                "date_created": "01-02-2024 10:00:00.000000",
                "date_registered": "01-02-2024 10:00:00.123456",
                "date_last_action": None,
            }
        ],
        "ChannelManager": [
            {"distant_node_id": node, "local_key": key, "n2n_channel_version": "1"}
            for node, key in (("n2", base64.b64encode(b"key").decode()), ("n3", "%"))
        ],
        "Node_states": [
            {
                "state_id": "node_state_1",
                "experiment_id": "e",
                "version_node_id": "2",
                "optimizer_state": None,
                "testing_dataset": {"path": "/t"},
            }
        ],
        "NodeProcessState": [{"node_id": "n1"}],
        "NodeConnectionState": [
            {"node_id": "n1", "state": "connected", "host": "h", "port": "1"}
        ],
        "NodeConnectionStateHistory": [
            {"node_id": "n1", "state": state, "host": "h", "port": "1"}
            for state in ("connecting", "connected")
        ],
        "Users": [
            user("user_admin", "admin@x", "Mon Jan  1 10:00:00 2024", user_role=1),
            user("user_a", "a@x", "2024-01-01T10:00:00.5", last_login="bad date"),
            user("user_dup", "a@x", "2024-01-01T10:00:00"),
        ],
        "Requests": [
            {
                "request_id": "request_1",
                "user_email": "r@x",
                "password_hash": "hash",
                "user_name": "n",
                "user_surname": "s",
                "user_role": 2,
                "request_status": "NEW",
                "creation_date": "2024-01-03T09:00:00",
            }
        ],
        "Mystery": [1],
    }

    migration = TinyDBMigration(node_db_path)
    migration.migrate(tables)

    report = migration.report
    assert {
        table: (r.read, r.migrated, len(r.skipped)) for table, r in report.items()
    } == {
        "NodeProcessState": (1, 0, 0),
        "Dlbs": (1, 1, 0),
        "Dlps": (1, 1, 0),
        "Datasets": (2, 1, 1),
        "DynamicDatasets": (3, 2, 1),
        "TrainingPlans": (1, 1, 0),
        "ChannelManager": (2, 1, 1),
        "Node_states": (1, 1, 0),
        "NodeConnectionStateHistory": (2, 2, 0),
        "NodeConnectionState": (1, 0, 0),
        "Users": (3, 2, 1),
        "Requests": (1, 1, 0),
        "Mystery": (1, 0, 0),
    }
    assert report["TrainingPlans"].dropped_fields == {"date_created"}
    assert "Mystery" in migration.format_report()

    assert query(node_db_path, "SELECT dlb_id, content FROM Dlbs") == [
        ("dlb_1", '{"dlb_id": "dlb_1", "loading_block_class": "C", "map": {}}')
    ]
    assert query(
        node_db_path,
        "SELECT dataset_id, parent_dataset_id, parent_dynamic_id FROM DynamicDatasets",
    ) == [("dyn_1", "ds_1", None), ("dyn_2", None, "dyn_1")]
    assert query(node_db_path, "SELECT date_registered FROM TrainingPlans") == [
        (utc_iso(datetime(2024, 2, 1, 10)),)
    ]
    assert query(node_db_path, "SELECT local_key FROM ChannelManager") == [(b"key",)]
    assert query(
        node_db_path, "SELECT state_id, version_node_id, state_entries FROM Node_states"
    ) == [
        (
            "node_state_1",
            "2",
            '{"optimizer_state": null, "testing_dataset": {"path": "/t"}}',
        )
    ]
    assert query(node_db_path, "SELECT state FROM NodeConnectionState ORDER BY id") == [
        ("connecting",),
        ("connected",),
    ]
    assert query(
        node_db_path, "SELECT user_id, creation_date, last_login FROM Users"
    ) == [
        ("user_admin", "2024-01-01T10:00:00Z", None),
        ("user_a", utc_iso(datetime(2024, 1, 1, 10)), "bad date"),
    ]


def test_migrates_researcher_tables(researcher_db_path):
    """Only the researcher's tables are created and filled; invalid rows skipped."""
    migration = TinyDBMigration(researcher_db_path)
    migration.migrate(
        {
            "SecaggManager": [
                {
                    "secagg_id": secagg_id,
                    "secagg_version": "1",
                    "secagg_elem": elem,
                    "parties": ["r", "n1"],
                    "experiment_id": "e",
                    "context": {"server_key": 5},
                }
                for secagg_id, elem in (("s1", 0), ("s2", 9))
            ],
            "Certificates": [{"component_id": "n1", "certificate": "PEM"}],
        }
    )

    assert {
        table: (r.read, r.migrated, len(r.skipped))
        for table, r in migration.report.items()
    } == {"SecaggManager": (2, 1, 1), "Certificates": (1, 1, 0)}
    assert query(
        researcher_db_path, "SELECT name FROM sqlite_master WHERE type = 'table'"
    ) == [("SecaggManager",), ("Certificates",)]


def test_refuses_a_database_holding_rows(researcher_db_path):
    """Rows already in a target table are kept and nothing is migrated."""
    TinyDBMigration(researcher_db_path).migrate(
        {"Certificates": [{"component_id": "n1", "certificate": "PEM"}]}
    )

    with pytest.raises(FedbiomedError, match="already holds rows in Certificates"):
        TinyDBMigration(researcher_db_path).migrate(
            {
                "Certificates": [{"component_id": "n1", "certificate": "OTHER"}],
                "SecaggManager": [
                    {
                        "secagg_id": "s1",
                        "secagg_version": "1",
                        "secagg_elem": 0,
                        "parties": [],
                        "experiment_id": "e",
                        "context": {},
                    }
                ],
            }
        )

    assert query(researcher_db_path, "SELECT certificate FROM Certificates") == [
        ("PEM",)
    ]
    assert query(researcher_db_path, "SELECT COUNT(*) FROM SecaggManager") == [(0,)]
