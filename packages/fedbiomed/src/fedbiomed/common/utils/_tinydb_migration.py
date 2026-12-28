# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

# TODO: remove the TinyDB migration before v7.0
# This file, and the other places marked with the same line: the script
# `envs/common/migrations/tinydb_to_sqlite.py`, the call in `common/config.py`, the
# export in `common/utils/__init__.py` and the test in `tests/test_config.py`

import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

from fedbiomed.common.constants import VAR_FOLDER_NAME, ErrorNumbers
from fedbiomed.common.exceptions import FedbiomedError
from fedbiomed.common.logger import logger

from ._config_utils import SHARE_DIR, get_component_config


def migrate_tinydb(config_path: str) -> None:
    """Migrates a component from its databases of Fed-BioMed v6.5 and before, once.

    Afterwards the configuration file names the SQLite database. Must run before
    anything reads the database path or opens the database, which creates it.

    Args:
        config_path: Path of the component's configuration file.

    Raises:
        FedbiomedError: If the migration fails.
    """
    config = get_component_config(config_path)
    component_id = config["default"]["id"]
    # The configuration may name either file: what is migrated is what exists
    db = Path(config["default"]["db"]).with_suffix(".sqlite")
    database = Path(os.path.abspath(Path(config_path).parent / db))
    # The component's own database and, on a node, the one of its GUI
    candidates = [
        database.with_suffix(".json"),
        Path(config_path).parents[1] / VAR_FOLDER_NAME / f"gui_db_{component_id}.json",
    ]
    sources = [str(path) for path in candidates if path.is_file()]

    migrated = False
    if database.is_file():
        with closing(sqlite3.connect(database)) as connection:
            # Set by the migration script on the databases it creates
            (migrated,) = connection.execute("PRAGMA user_version").fetchone()

    if sources and not migrated:
        script = os.path.join(
            SHARE_DIR, "envs", "common", "migrations", "tinydb_to_sqlite.py"
        )
        result = subprocess.run(
            [sys.executable, script, config_path, *sources],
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
            # The reason is the last line, after what the script logged
            reason = result.stderr.strip().rpartition("\n")[2]
            logger.error(f"Migration failed: {reason}")
            raise FedbiomedError(
                f"{ErrorNumbers.FB634.value}: Cannot migrate {', '.join(sources)}: "
                f"{reason}"
            )
        # The script's own log, at its level, for the component's log to hold it
        logger.warning(f"Output of the database migration:\n{result.stderr.strip()}")
        for source in map(Path, sources):
            old = source.with_name(f"OLD_{source.name}")
            if old.exists():
                logger.warning(f"{source} not renamed: {old.name} already exists")
            else:
                source.rename(old)
                logger.warning(f"Old database {source} renamed to {old.name}")

    # Last, once all succeeded: a failed migration leaves the file as it was
    if config["default"]["db"] != str(db):
        config["default"]["db"] = str(db)
        with open(config_path, "w", encoding="UTF-8") as file:
            config.write(file)
