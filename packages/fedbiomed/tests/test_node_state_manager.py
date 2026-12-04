import os
from unittest.mock import patch

import pytest
from fedbiomed.common.constants import NODE_STATE_PREFIX
from fedbiomed.common.db import get_database
from fedbiomed.common.exceptions import (
    FedbiomedError,
    FedbiomedNodeStateManagerError,
    FedbiomedVersionError,
)
from fedbiomed.node.db_entries import NodeStateEntry
from fedbiomed.node.node_state_manager import NodeStateFileName, NodeStateManager
from testsupport.fake_uuid import FakeUuid

STATE = {
    "optimizer_state": {"optimizer_type": "Adam", "state_path": "/var/optim"},
    "testing_dataset": None,
}


@pytest.fixture
def db_path(tmp_path):
    return str(tmp_path / "node.json")


@pytest.fixture
def manager(tmp_path, db_path):
    return NodeStateManager(dir=str(tmp_path), node_id="node_1", db_path=db_path)


@pytest.fixture
def fake_uuid():
    with patch("uuid.uuid4", autospec=True, return_value=FakeUuid()):
        yield NODE_STATE_PREFIX + str(FakeUuid.VALUE)


def test_added_state_is_returned_as_given(manager, fake_uuid):
    manager.initialize()

    assert manager.add("exp_1", dict(STATE)) == fake_uuid
    assert manager.get("exp_1", fake_uuid) == STATE


def test_add_does_not_change_the_given_state(manager):
    manager.initialize()
    state = dict(STATE)

    manager.add("exp_1", state)

    assert state == STATE


def test_adding_again_in_a_round_keeps_its_state(manager):
    manager.initialize()
    state_id = manager.add("exp_1", {"step": 1})

    with pytest.raises(FedbiomedError, match="FB634"):
        manager.add("exp_1", {"step": 2})
    assert manager.get("exp_1", state_id) == {"step": 1}


def test_state_is_read_back_by_the_next_round(tmp_path, db_path):
    previous = NodeStateManager(str(tmp_path), "node_1", db_path)
    previous.initialize()
    state_id = previous.add("exp_1", dict(STATE))

    current = NodeStateManager(str(tmp_path), "node_1", db_path)
    current.initialize(previous_state_id=state_id)

    assert current.get("exp_1", current.previous_state_id) == STATE


def test_add_needs_initialize(manager):
    with pytest.raises(FedbiomedNodeStateManagerError, match="not initialized"):
        manager.add("exp_1", dict(STATE))


@pytest.mark.parametrize(
    "experiment_id, state_id",
    [("exp_1", "unknown"), ("exp_2", NODE_STATE_PREFIX + str(FakeUuid.VALUE))],
    ids=["unknown state", "state of another experiment"],
)
def test_get_refuses_state_not_saved_for_the_experiment(
    manager, fake_uuid, experiment_id, state_id
):
    manager.initialize()
    manager.add("exp_1", dict(STATE))

    with pytest.raises(FedbiomedNodeStateManagerError, match="no entries matching"):
        manager.get(experiment_id, state_id)


def test_get_refuses_state_of_incompatible_version(manager, db_path):
    with get_database(db_path).transaction() as session:
        session.add(
            NodeStateEntry(
                state_id="s1",
                experiment_id="exp_1",
                version_node_id="99",
                state_entries={},
            )
        )

    with pytest.raises(FedbiomedVersionError, match="FB625"):
        manager.get("exp_1", "s1")


def test_initialize_creates_the_node_state_folder(manager, tmp_path):
    manager.initialize(previous_state_id="previous")

    expected = os.path.join(str(tmp_path), "var", "node_state_node_1")
    assert manager.get_node_state_base_dir() == expected
    assert os.path.isdir(expected)
    assert manager.previous_state_id == "previous"
    assert manager.state_id.startswith(NODE_STATE_PREFIX)


def test_initialize_for_testing_creates_nothing(manager):
    manager.initialize(testing=True)

    assert manager.state_id is None
    assert manager.get_node_state_base_dir() is None


def test_initialize_fails_when_folder_cannot_be_created(manager):
    with patch("os.makedirs", side_effect=PermissionError):
        with pytest.raises(FedbiomedNodeStateManagerError, match="Failing to create"):
            manager.initialize()


@pytest.mark.parametrize(
    "element, prefix",
    [
        (NodeStateFileName.OPTIMIZER, "optim_state"),
        (NodeStateFileName.MODEL_WEIGHTS, "persistent_model_weights"),
        (NodeStateFileName.PREPROC, "preproc"),
    ],
    ids=["optimizer", "model weights", "preproc"],
)
def test_file_name_is_in_the_experiment_folder(
    manager, tmp_path, fake_uuid, element, prefix
):
    manager.initialize()

    path = manager.generate_folder_and_create_file_name("exp_1", 4, element)

    folder = os.path.join(
        str(tmp_path), "var", "node_state_node_1", "experiment_id_exp_1"
    )
    assert path == os.path.join(folder, f"{prefix}_4_{fake_uuid}")
    assert os.path.isdir(folder)


def test_file_name_needs_initialize(manager):
    with pytest.raises(
        FedbiomedNodeStateManagerError, match="has not been initialized"
    ):
        manager.generate_folder_and_create_file_name(
            "exp_1", 4, NodeStateFileName.OPTIMIZER
        )


def test_file_name_fails_when_folder_cannot_be_created(manager):
    manager.initialize()

    with patch("os.makedirs", side_effect=PermissionError):
        with pytest.raises(FedbiomedNodeStateManagerError, match="Failing to create"):
            manager.generate_folder_and_create_file_name(
                "exp_1", 4, NodeStateFileName.OPTIMIZER
            )


@pytest.mark.parametrize("entry", NodeStateFileName.list())
def test_file_names_take_round_and_state_id(entry):
    assert entry % ("round", "state") != entry
