import pytest
from fedbiomed.common.constants import SecaggElementTypes
from fedbiomed.common.exceptions import FedbiomedSecaggError
from fedbiomed.common.secagg_manager import SecaggDhManager, SecaggServkeyManager
from fedbiomed.node.secagg_manager import SecaggManager


@pytest.mark.parametrize(
    "element, manager_class",
    [
        (SecaggElementTypes.SERVER_KEY, SecaggServkeyManager),
        (SecaggElementTypes.DIFFIE_HELLMAN, SecaggDhManager),
    ],
)
def test_element_type_selects_its_manager(node_db_path, element, manager_class):
    assert isinstance(SecaggManager(node_db_path, element.value)(), manager_class)


def test_unknown_element_type_refused(node_db_path):
    with pytest.raises(FedbiomedSecaggError):
        SecaggManager(node_db_path, 3)()


def test_element_type_without_manager_refused(node_db_path, monkeypatch):
    monkeypatch.setattr(SecaggManager, "element2class", {})

    with pytest.raises(FedbiomedSecaggError):
        SecaggManager(node_db_path, SecaggElementTypes.SERVER_KEY.value)()
