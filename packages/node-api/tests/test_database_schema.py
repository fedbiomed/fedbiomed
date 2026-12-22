"""The latest database version against the models, those of the node API included."""

from importlib import import_module

from alembic import command
from alembic.config import Config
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


def _schema(engine):
    """Description of each table, independent of the order of its columns."""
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


def test_latest_version_matches_the_models(tmp_path):
    """A model changed without its revision would not reach existing databases."""
    from_models = create_engine(f"sqlite:///{tmp_path}/models.sqlite")
    # Other test modules define models too
    tables = [
        mapper.local_table
        for mapper in DatabaseEntry.registry.mappers
        if mapper.class_.__module__.startswith("fedbiomed")
    ]
    DatabaseEntry.metadata.create_all(from_models, tables=tables)

    from_revisions = create_engine(f"sqlite:///{tmp_path}/revisions.sqlite")
    config = Config()
    config.set_main_option("script_location", "fedbiomed.common:migrations")
    with from_revisions.begin() as connection:
        config.attributes["connection"] = connection
        command.upgrade(config, "head")

    assert _schema(from_revisions) == _schema(from_models)
