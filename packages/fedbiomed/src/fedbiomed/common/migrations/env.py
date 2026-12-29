# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

"""
Run by Alembic for each command, to connect to the database to migrate.

A component gives its own connection. A developer writing a revision gives a
development database, and the type of component:
`alembic -n node -x database=dev.sqlite <command>`.
"""

from importlib import import_module

from alembic import context
from sqlalchemy import create_engine

# Modules defining the tables of each type of component
MODELS = {
    "node": (
        "fedbiomed.common.db_entries",
        "fedbiomed.common.jobs",
        "fedbiomed.node.db_entries",
        "fedbiomed_node_api.db_entries",
    ),
    "researcher": ("fedbiomed.common.db_entries",),
}

connection = context.config.attributes.get("connection")

if connection is not None:
    # The transaction belongs to the caller
    context.configure(connection=connection)
    context.run_migrations()
else:
    # Imported here as only writing a revision compares the models: applying one
    # must not depend on them, nor on the optional node API package
    from fedbiomed.common.db import DatabaseEntry

    # Importing a module registers its tables in the metadata
    for module in MODELS[context.config.config_ini_section]:
        import_module(module)

    database = context.get_x_argument(as_dictionary=True)["database"]
    with create_engine(f"sqlite:///{database}").begin() as connection:
        context.configure(
            connection=connection,
            target_metadata=DatabaseEntry.metadata,
            # SQLite changes most columns and constraints by rebuilding the table
            render_as_batch=True,
        )
        context.run_migrations()
