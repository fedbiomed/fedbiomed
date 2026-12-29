"""The latest database version of each type of component against its models."""

from importlib import import_module

import pytest
from fedbiomed.common.db import DatabaseEntry
from fedbiomed.common.db_migrations import upgrade_database
from sqlalchemy import create_engine, inspect

# Modules defining the tables of each type of component
MODELS = {
    "NODE": (
        "fedbiomed.common.db_entries",
        "fedbiomed.common.jobs",
        "fedbiomed.node.db_entries",
        "fedbiomed_node_api.db_entries",
    ),
    "RESEARCHER": ("fedbiomed.common.db_entries",),
}


@pytest.fixture(params=MODELS)
def component_type(request):
    return request.param


@pytest.fixture
def from_models(tmp_path, component_type):
    """Database created from the models, without revisions."""
    engine = create_engine(f"sqlite:///{tmp_path}/models.sqlite")
    # Other test modules define models too
    # Importing a module registers its tables in the metadata
    for module in MODELS[component_type]:
        import_module(module)
    tables = [
        mapper.local_table
        for mapper in DatabaseEntry.registry.mappers
        if mapper.class_.__module__.startswith(MODELS[component_type])
    ]
    DatabaseEntry.metadata.create_all(engine, tables=tables)
    return engine


def _describe_schema(engine):
    """Describes each table, whatever the order of its columns and constraints."""
    inspector = inspect(engine)
    return {
        table: {
            "columns": {
                column["name"]: (
                    str(column["type"]),
                    column["nullable"],
                    column["default"],
                )
                for column in inspector.get_columns(table)
            },
            "primary_key": inspector.get_pk_constraint(table),
            "foreign_keys": sorted(map(str, inspector.get_foreign_keys(table))),
            "unique": sorted(map(str, inspector.get_unique_constraints(table))),
            "checks": sorted(map(str, inspector.get_check_constraints(table))),
            "indexes": sorted(map(str, inspector.get_indexes(table))),
        }
        for table in inspector.get_table_names()
        if table != "alembic_version"
    }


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


def test_latest_version_matches_the_models(tmp_path, component_type, from_models):
    """A model changed without its revision would not reach existing databases."""

    upgrade_database(f"{tmp_path}/revisions.sqlite", component_type)
    from_revisions = create_engine(f"sqlite:///{tmp_path}/revisions.sqlite")

    assert _describe_schema(from_revisions) == _describe_schema(from_models)
