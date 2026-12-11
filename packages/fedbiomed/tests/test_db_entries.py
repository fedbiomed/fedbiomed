from datetime import datetime, timedelta, timezone

import fedbiomed.common.db as db_mod
import pytest
from fedbiomed.common.db import get_database
from fedbiomed.common.exceptions import FedbiomedError
from fedbiomed.node.db_entries import (
    ChannelEntry,
    DatasetEntry,
    DlbEntry,
    DlpEntry,
    DynamicDatasetEntry,
    NodeConnectionStateEntry,
    NodeProcessStateEntry,
    NodeStateEntry,
    TrainingPlanEntry,
    utc_iso,
)
from sqlalchemy import delete, inspect, select


@pytest.fixture
def db_path(tmp_path):
    return str(tmp_path / "node.sqlite")


@pytest.fixture
def database(db_path):
    database = get_database(db_path)
    database.create_tables(
        [
            DatasetEntry,
            DynamicDatasetEntry,
            DlpEntry,
            DlbEntry,
            ChannelEntry,
            NodeStateEntry,
            NodeProcessStateEntry,
            NodeConnectionStateEntry,
            TrainingPlanEntry,
        ]
    )
    return database


def _dataset(**kwargs):
    return {
        "name": "n",
        "data_type": "csv",
        "tags": ["t"],
        "description": "d",
        "path": "/data",
        "shape": {"csv": [10, 2]},
        "dtypes": {"c": "int"},
        **kwargs,
    }


def _dynamic_dataset(**kwargs):
    return {
        "path": "/data/dyn",
        "researcher_id": "r",
        "experiment_id": "e",
        "processing_id": "p",
        "parent_dataset_id": "dataset_1",
        **kwargs,
    }


def _dlp(**kwargs):
    return {
        "dlp_id": "dlp_1",
        "dlp_name": "plan",
        "target_dataset_type": "medical-folder",
        "loading_blocks": {"key": "dlb_1"},
        "key_paths": {"key": ["a", "b"]},
        **kwargs,
    }


def _dlb(**kwargs):
    return {
        "dlb_id": "dlb_1",
        "content": {
            "dlb_id": "dlb_1",
            "loading_block_class": "Block",
            "loading_block_module": "module",
            "map": {"k": ["v"]},
        },
        **kwargs,
    }


def _channel(**kwargs):
    return {
        "distant_node_id": "node_2",
        "local_key": b"\x00private key",
        "n2n_channel_version": "1.0",
        **kwargs,
    }


def _node_state(**kwargs):
    return {
        "state_id": "node_state_1",
        "experiment_id": "exp_1",
        "version_node_id": "2",
        # Nested dicts and unset values are kept as saved
        "state_entries": {
            "optimizer_state": None,
            "persistent_model_weights": {"state_path": "/var/weights"},
        },
        **kwargs,
    }


def _process_state(**kwargs):
    return {
        "node_id": "node_1",
        "node_name": "node",
        "state": "running",
        "action": "start",
        "pid": 42,
        "actor": {"source": "cli", "local_username": "user"},
        "started_at": "2026-12-09T10:00:00Z",
        "node_args": {"gpu": False, "gpu_num": 1},
        "background": True,
        **kwargs,
    }


def _connection_state(**kwargs):
    return {
        "node_id": "node_1",
        "state": "connected",
        "host": "localhost",
        "port": "50051",
        "mtls": True,
        "certificate": {"cert_subject": "CN=researcher"},
        "updated_at": "2026-12-09T10:00:00Z",
        **kwargs,
    }


def _training_plan(**kwargs):
    return {
        "training_plan_id": "training_plan_1",
        "name": "plan",
        "description": "d",
        "hash": "abc",
        "algorithm": "SHA256",
        "training_plan": "class Plan: pass",
        "training_plan_type": "requested",
        "training_plan_status": "Pending",
        "date_created": "2026-12-11T10:00:00Z",
        "date_modified": "2026-12-11T10:00:00Z",
        "date_registered": "2026-12-11T10:00:00Z",
        "researcher_id": "researcher_1",
        **kwargs,
    }


def _add(database, *entries):
    with database.transaction() as session:
        session.add_all(entries)


def _parent():
    """The registered dataset `_dynamic_dataset` derives from."""
    return DatasetEntry.from_dict(_dataset(dataset_id="dataset_1"))


def _child():
    return DynamicDatasetEntry.from_dict(_dynamic_dataset(dataset_id="child"))


def _grandchild():
    """Derived from `_child`, a dynamic dataset."""
    return DynamicDatasetEntry.from_dict(
        _dynamic_dataset(
            dataset_id="grandchild", parent_dataset_id=None, parent_dynamic_id="child"
        )
    )


@pytest.mark.parametrize(
    "model, data, key, prefix",
    [
        (DatasetEntry, _dataset(), "dataset_id", "dataset_"),
        (DynamicDatasetEntry, _dynamic_dataset(), "dataset_id", "dynamic_dataset_"),
        (
            TrainingPlanEntry,
            _training_plan(training_plan_id=None),
            "training_plan_id",
            "training_plan_",
        ),
    ],
)
def test_id_is_generated_unless_given(model, data, key, prefix):
    assert getattr(model.from_dict(data), key).startswith(prefix)
    assert getattr(model.from_dict({**data, key: "given"}), key) == "given"


@pytest.mark.parametrize(
    "model, entry_id, data",
    [
        (
            DatasetEntry,
            "d1",
            _dataset(dataset_id="d1", shape={"m": [1]}, dataset_parameters={"a": [1]}),
        ),
        (DynamicDatasetEntry, "d1", _dynamic_dataset(dataset_id="d1")),
        (DlpEntry, "dlp_1", _dlp()),
        (DlbEntry, "dlb_1", _dlb()),
        (ChannelEntry, "node_2", _channel()),
        (NodeStateEntry, "node_state_1", _node_state()),
        (NodeProcessStateEntry, "node_1", _process_state()),
        (TrainingPlanEntry, "training_plan_1", _training_plan(notes="ok")),
    ],
)
def test_entry_round_trip(database, model, entry_id, data):
    _add(database, _parent(), model.from_dict(data))
    with database.transaction() as session:
        assert session.get(model, entry_id).to_dict() == data


def test_connection_states_are_numbered_in_the_order_they_are_added(database):
    first, second = _connection_state(), _connection_state(state="failed")
    _add(database, NodeConnectionStateEntry.from_dict(first))
    _add(database, NodeConnectionStateEntry.from_dict(second))

    with database.transaction() as session:
        rows = session.scalars(select(NodeConnectionStateEntry).order_by("id"))
        assert [row.to_dict() for row in rows] == [
            {"id": 1, **first},
            {"id": 2, **second},
        ]


@pytest.mark.parametrize(
    "model, data",
    [
        (NodeProcessStateEntry, _process_state()),
        (NodeConnectionStateEntry, _connection_state()),
        (TrainingPlanEntry, _training_plan()),
    ],
    ids=["process", "connection", "training plan"],
)
def test_tables_polled_by_the_gui_log_writes_only(database, monkeypatch, model, data):
    operations = []
    monkeypatch.setattr(
        db_mod.logger,
        "security_event",
        lambda **fields: operations.append(fields["operation"]),
    )

    _add(database, model.from_dict(data))
    with database.transaction() as session:
        session.scalars(select(model)).all()

    assert operations == ["insert"]


@pytest.mark.parametrize(
    "model, data",
    [
        (DatasetEntry, _dataset(data_type="tabular")),
        (DynamicDatasetEntry, _dynamic_dataset(data_type="tabular")),
        (DlpEntry, _dlp(target_dataset_type="tabular")),
        (TrainingPlanEntry, _training_plan(training_plan_type="default")),
        (TrainingPlanEntry, _training_plan(training_plan_status="approved")),
    ],
)
def test_enum_columns_accept_only_their_enum_values(database, model, data):
    with pytest.raises(FedbiomedError, match="FB634.*CHECK constraint failed"):
        _add(database, _parent(), model.from_dict(data))


def test_dynamic_dataset_accepts_unset_data_type(database):
    _add(database, _parent(), DynamicDatasetEntry.from_dict(_dynamic_dataset()))


def test_custom_dataset_has_no_shape_nor_dtypes(database):
    data = _dataset(dataset_id="d1", data_type="custom", shape=None, dtypes=None)
    _add(database, DatasetEntry.from_dict(data))
    with database.transaction() as session:
        assert "shape" not in session.get(DatasetEntry, "d1").to_dict()


@pytest.mark.parametrize("tags", ["t", [1]])
def test_tags_must_be_a_list_of_strings(tags):
    with pytest.raises(FedbiomedError, match="FB632.*Dataset.tags: expected a list"):
        DatasetEntry.from_dict(_dataset(tags=tags))


def test_tags_are_checked_when_assigned(database):
    _add(database, _parent())
    with pytest.raises(FedbiomedError, match="FB632.*Dataset.tags: expected a list"):
        with database.transaction() as session:
            session.get(DatasetEntry, "dataset_1").tags = 5


def test_dlp_name_needs_four_characters(database):
    with pytest.raises(FedbiomedError, match="FB316.*at least 4 characters"):
        _add(database, DlpEntry.from_dict(_dlp(dlp_name="abc")))


def test_dlp_name_is_unique(database):
    _add(database, DlpEntry.from_dict(_dlp()))
    with pytest.raises(
        FedbiomedError, match="FB634.*UNIQUE constraint failed: Dlps.dlp_name"
    ):
        _add(database, DlpEntry.from_dict(_dlp(dlp_id="dlp_2")))


@pytest.mark.parametrize(
    "column, other",
    [("name", {"hash": "def"}), ("hash", {"name": "other plan"})],
)
def test_training_plan_name_and_hash_are_unique(database, column, other):
    _add(database, TrainingPlanEntry.from_dict(_training_plan()))
    with pytest.raises(
        FedbiomedError, match=f"FB634.*UNIQUE constraint failed: TrainingPlans.{column}"
    ):
        _add(
            database,
            TrainingPlanEntry.from_dict(
                _training_plan(training_plan_id="training_plan_2", **other)
            ),
        )


def test_dataset_and_its_dlp_are_saved_in_one_transaction(database):
    _add(
        database,
        DatasetEntry.from_dict(_dataset(dlp_id="dlp_1")),
        DlpEntry.from_dict(_dlp()),
    )


def test_dataset_refuses_unknown_dlp(database):
    with pytest.raises(FedbiomedError, match="FB634.*FOREIGN KEY constraint failed"):
        _add(database, DatasetEntry.from_dict(_dataset(dlp_id="unknown")))


def test_dlp_in_use_cannot_be_deleted(database):
    _add(
        database,
        DlpEntry.from_dict(_dlp()),
        DatasetEntry.from_dict(_dataset(dlp_id="dlp_1")),
    )
    with pytest.raises(FedbiomedError, match="FB634.*FOREIGN KEY constraint failed"):
        with database.transaction() as session:
            session.execute(delete(DlpEntry).where(DlpEntry.dlp_id == "dlp_1"))


def test_dlp_not_in_use_can_be_deleted(database):
    _add(database, DlpEntry.from_dict(_dlp()))
    with database.transaction() as session:
        session.delete(session.get(DlpEntry, "dlp_1"))
    with database.transaction() as session:
        assert session.get(DlpEntry, "dlp_1") is None


def test_dlp_loaded_from_its_dataset_is_logged_as_read(database, monkeypatch):
    _add(
        database,
        DlpEntry.from_dict(_dlp()),
        DatasetEntry.from_dict(_dataset(dlp_id="dlp_1")),
    )
    tables = []
    monkeypatch.setattr(
        db_mod.logger,
        "security_event",
        lambda **fields: tables.append((fields["operation"], fields["table"])),
    )

    with database.transaction() as session:
        dataset = session.scalars(select(DatasetEntry)).one()
        assert dataset.dlp.dlp_name == "plan"

    assert tables == [("select", "Datasets"), ("select", "Dlps")]


def test_dynamic_dataset_parents_are_indexed(database):
    indexes = inspect(database._engine).get_indexes("DynamicDatasets")
    assert sorted(index["column_names"] for index in indexes) == [
        ["parent_dataset_id"],
        ["parent_dynamic_id"],
    ]


def test_parent_and_derived_datasets_are_saved_in_one_transaction(database):
    # The registered parent is inserted first even when added last; derived
    # datasets are inserted in the order they are added
    _add(database, _child(), _grandchild(), _parent())


@pytest.mark.parametrize(
    "parents, refusal",
    [
        ({"parent_dataset_id": "unknown"}, "FOREIGN KEY constraint failed"),
        (
            {"parent_dataset_id": None, "parent_dynamic_id": "unknown"},
            "FOREIGN KEY constraint failed",
        ),
        ({"parent_dynamic_id": "child"}, "CHECK constraint failed"),
        ({"parent_dataset_id": None}, "CHECK constraint failed"),
    ],
    ids=["unknown dataset", "unknown dynamic dataset", "two parents", "no parent"],
)
def test_dynamic_dataset_needs_exactly_one_existing_parent(database, parents, refusal):
    _add(database, _parent(), _child())

    with pytest.raises(FedbiomedError, match=f"FB634.*{refusal}"):
        _add(database, DynamicDatasetEntry.from_dict(_dynamic_dataset(**parents)))


@pytest.mark.parametrize(
    "model, dataset_id",
    [(DatasetEntry, "dataset_1"), (DynamicDatasetEntry, "child")],
)
def test_dataset_with_derived_datasets_cannot_be_deleted(database, model, dataset_id):
    _add(database, _parent(), _child(), _grandchild())

    with pytest.raises(FedbiomedError, match="FB634.*FOREIGN KEY constraint failed"):
        with database.transaction() as session:
            session.execute(delete(model).where(model.dataset_id == dataset_id))


def test_channel_local_key_is_not_logged(database, monkeypatch):
    events = []
    monkeypatch.setattr(
        db_mod.logger, "security_event", lambda **fields: events.append(fields)
    )

    _add(database, ChannelEntry.from_dict(_channel()))

    assert "local_key=<redacted>" in events[0]["db_args"]
    assert "private key" not in events[0]["db_args"]


@pytest.mark.parametrize(
    "moment",
    [
        datetime(2026, 12, 11, 10, 0, 0, 123456, tzinfo=timezone.utc),
        datetime(2026, 12, 11, 11, 0, 0, tzinfo=timezone(timedelta(hours=1))),
    ],
    ids=["utc", "other zone"],
)
def test_date_value_is_the_utc_second(moment):
    assert utc_iso(moment) == "2026-12-11T10:00:00Z"


def test_date_value_defaults_to_now():
    before = utc_iso(datetime.now(timezone.utc))

    assert before <= utc_iso() <= utc_iso(datetime.now(timezone.utc))
