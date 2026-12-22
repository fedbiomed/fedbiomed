# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

# TODO: remove in v7.0 (issue #1944), with `envs/common/migrations/tinydb_to_sqlite.py`
# and the calls in `common/config.py` and `common/cli.py`

import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

from fedbiomed.common.constants import VAR_FOLDER_NAME, ErrorNumbers
from fedbiomed.common.exceptions import FedbiomedError
from fedbiomed.common.logger import logger

from ._config_utils import SHARE_DIR


def migrate_tinydb(root: str, component_id: str, db_path: str) -> None:
    """Migrates a component's databases of Fed-BioMed v6.5 and before, once.

    Must run before anything opens the component's database, which creates it.

    Args:
        root: Root directory of the component.
        component_id: ID of the component.
        db_path: Path of the component's database, as in its configuration.

    Raises:
        FedbiomedError: If the migration fails, or if the component
            has both old databases and a new one they were not migrated into.
    """
    database = Path(db_path).with_suffix(".sqlite")
    # The component's own database and, on a node, the one of its GUI
    candidates = [
        database.with_suffix(".json"),
        Path(root) / VAR_FOLDER_NAME / f"gui_db_{component_id}.json",
    ]
    sources = [str(path) for path in candidates if path.is_file()]
    if not sources:
        return

    if database.is_file():
        with closing(sqlite3.connect(database)) as connection:
            # Set by the migration script on the databases it creates
            (migrated,) = connection.execute("PRAGMA user_version").fetchone()
        if migrated:
            return
        raise FedbiomedError(
            f"{ErrorNumbers.FB634.value}: {', '.join(sources)} from Fed-BioMed v6.5 "
            f"or before were not migrated, and {database} already exists. Move "
            f"{database} away to migrate them, or move them away to keep using it."
        )

    script = os.path.join(
        SHARE_DIR, "envs", "common", "migrations", "tinydb_to_sqlite.py"
    )
    result = subprocess.run(
        [sys.executable, script, str(database), *sources],
        capture_output=True,
        text=True,
    )
    logger.security_event(
        operation="database_migration",
        status="failure" if result.returncode else "success",
        component_id=component_id,
        sources=sources,
        database=str(database),
    )
    if result.returncode:
        raise FedbiomedError(
            f"{ErrorNumbers.FB634.value}: Cannot migrate {', '.join(sources)}: "
            f"{result.stderr.strip()}"
        )
    # A warning, for the skipped rows to show at the default log level
    logger.warning(result.stdout)
