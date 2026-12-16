import pytest
from fedbiomed.common.constants import SecaggElementTypes, __secagg_element_version__
from fedbiomed.common.db import get_database
from fedbiomed.common.db_entries import SecaggEntry
from fedbiomed.common.exceptions import FedbiomedSecaggError, FedbiomedVersionError
from fedbiomed.common.secagg_manager import SecaggDhManager, SecaggServkeyManager

_PARTIES = ["researcher", "node-1", "node-2"]
_EXPERIMENT = "experiment-1"

# Each manager, its element type and a context as its callers give it
_MANAGERS = [
    pytest.param(
        SecaggServkeyManager,
        SecaggElementTypes.SERVER_KEY,
        # Biprime has hundreds of digits: beyond SQLite's integer range
        {"server_key": 123456789, "biprime": 2**2048 + 1},
        id="servkey",
    ),
    pytest.param(
        SecaggDhManager,
        SecaggElementTypes.DIFFIE_HELLMAN,
        {"node-1": b"DH_KEY_1", "node-2": b"DH_KEY_2"},
        id="dh",
    ),
]


@pytest.mark.parametrize("manager_class, element, context", _MANAGERS)
def test_add_get_remove(node_db_path, manager_class, element, context):
    """An added element is read back as given until it is removed."""
    manager = manager_class(node_db_path)

    manager.add("secagg-1", _PARTIES, context, _EXPERIMENT)

    assert manager.get("secagg-1", _EXPERIMENT) == {
        "secagg_id": "secagg-1",
        "secagg_version": str(__secagg_element_version__),
        "secagg_elem": element.value,
        "parties": _PARTIES,
        "experiment_id": _EXPERIMENT,
        "context": context,
    }
    assert manager.remove("secagg-1", _EXPERIMENT) is True
    assert manager.get("secagg-1", _EXPERIMENT) is None


@pytest.mark.parametrize(
    "manager_class", [SecaggServkeyManager, SecaggDhManager], ids=["servkey", "dh"]
)
def test_missing_element(node_db_path, manager_class):
    """An unknown secagg ID is read as None and reported as not removed."""
    manager = manager_class(node_db_path)

    assert manager.get("unknown", _EXPERIMENT) is None
    assert manager.remove("unknown", _EXPERIMENT) is False


@pytest.mark.parametrize("manager_class, element, context", _MANAGERS)
def test_add_existing_secagg_id(node_db_path, manager_class, element, context):
    """An element is never replaced, whatever its parties or experiment."""
    manager = manager_class(node_db_path)
    manager.add("secagg-1", _PARTIES, context, _EXPERIMENT)

    with pytest.raises(FedbiomedSecaggError):
        manager.add("secagg-1", ["researcher", "node-3"], context, "experiment-2")

    assert manager.get("secagg-1", _EXPERIMENT)["parties"] == _PARTIES


@pytest.mark.parametrize("manager_class, element, context", _MANAGERS)
def test_other_experiment(node_db_path, manager_class, element, context):
    """An element is neither read nor removed for another experiment."""
    manager = manager_class(node_db_path)
    manager.add("secagg-1", _PARTIES, context, _EXPERIMENT)

    with pytest.raises(FedbiomedSecaggError):
        manager.get("secagg-1", "experiment-2")
    with pytest.raises(FedbiomedSecaggError):
        manager.remove("secagg-1", "experiment-2")

    assert manager.get("secagg-1", _EXPERIMENT) is not None


def test_other_element_type(node_db_path):
    """An element is neither read nor removed by the manager of another element type."""
    servkey = SecaggServkeyManager(node_db_path)
    dh = SecaggDhManager(node_db_path)
    servkey.add("servkey-1", _PARTIES, {"server_key": 1, "biprime": 2}, _EXPERIMENT)
    dh.add("dh-1", _PARTIES, {"node-1": b"DH_KEY_1"}, _EXPERIMENT)

    with pytest.raises(FedbiomedSecaggError):
        dh.get("servkey-1", _EXPERIMENT)
    with pytest.raises(FedbiomedSecaggError):
        dh.remove("servkey-1", _EXPERIMENT)
    with pytest.raises(FedbiomedSecaggError):
        servkey.get("dh-1", _EXPERIMENT)
    with pytest.raises(FedbiomedSecaggError):
        servkey.remove("dh-1", _EXPERIMENT)

    assert servkey.get("servkey-1", _EXPERIMENT) is not None
    assert dh.get("dh-1", _EXPERIMENT) is not None


def test_incompatible_version(node_db_path):
    """An element stored in an incompatible format is refused."""
    manager = SecaggServkeyManager(node_db_path)
    with get_database(node_db_path).transaction() as session:
        session.add(
            SecaggEntry(
                secagg_id="secagg-1",
                secagg_version=f"{__secagg_element_version__.major + 1}.0",
                secagg_elem=SecaggElementTypes.SERVER_KEY.value,
                parties=_PARTIES,
                experiment_id=_EXPERIMENT,
                context={"server_key": 1, "biprime": 2},
            )
        )

    with pytest.raises(FedbiomedVersionError):
        manager.get("secagg-1", _EXPERIMENT)
