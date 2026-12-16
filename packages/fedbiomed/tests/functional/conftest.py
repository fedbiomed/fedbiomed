"""Marks every test under this directory as `functional`.

Select them with `pytest -m functional`, skip them with `-m "not functional"`.
"""

from pathlib import Path

import pytest

_HERE = Path(__file__).parent


def pytest_collection_modifyitems(config, items):
    # Hooks see the whole session: mark only the items under this directory.
    for item in items:
        if Path(str(item.fspath)).is_relative_to(_HERE):
            item.add_marker(pytest.mark.functional)
