"""The latest database version against the models, those of the node API included."""

from importlib import import_module

from fedbiomed.common.db import DatabaseEntry
from fedbiomed.common.db_migrations import describe_schema, upgrade_database
from sqlalchemy import create_engine

# Importing a module registers its tables in the metadata
for module in (
    "fedbiomed.common.db_entries",
    "fedbiomed.common.jobs",
    "fedbiomed.node.db_entries",
    "fedbiomed_node_api.db_entries",
):
    import_module(module)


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

    upgrade_database(f"{tmp_path}/revisions.sqlite")
    from_revisions = create_engine(f"sqlite:///{tmp_path}/revisions.sqlite")

    with from_models.connect() as models, from_revisions.connect() as revisions:
        assert describe_schema(revisions) == describe_schema(models)
