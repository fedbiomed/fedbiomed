"""The tables of the models, those of the node API included."""

from importlib import import_module

import pytest
from fedbiomed.common.db import DatabaseEntry
from sqlalchemy import create_engine, inspect

# Importing a module registers its tables in the metadata
for module in (
    "fedbiomed.common.db_entries",
    "fedbiomed.common.jobs",
    "fedbiomed.node.db_entries",
    "fedbiomed_node_api.db_entries",
):
    import_module(module)


@pytest.fixture
def from_models(tmp_path):
    """Database created from the models."""
    engine = create_engine(f"sqlite:///{tmp_path}/models.sqlite")
    # Other test modules define models too
    tables = [
        mapper.local_table
        for mapper in DatabaseEntry.registry.mappers
        if mapper.class_.__module__.startswith("fedbiomed")
    ]
    DatabaseEntry.metadata.create_all(engine, tables=tables)
    return engine


def test_constraints_of_the_models_are_named(from_models):
    """Rebuilding a table to migrate it would lose an unnamed constraint."""
    inspector = inspect(from_models)
    for table in inspector.get_table_names():
        for constraint in (
            *inspector.get_check_constraints(table),
            *inspector.get_unique_constraints(table),
            *inspector.get_foreign_keys(table),
        ):
            # A check written as text without a name gets `ck_<table>_`
            assert constraint["name"] and not constraint["name"].endswith("_"), (
                f"{table}: {constraint}"
            )
