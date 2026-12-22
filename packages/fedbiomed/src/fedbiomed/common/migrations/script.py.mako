# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

"""${message}

${"Major" if up_revision.endswith(".0") else "Minor"}: <reason, see docs/developer/database-migrations.md>
"""

import sqlalchemy as sa
from alembic import op
${imports if imports else ""}
revision = "${up_revision}"
down_revision = ${'"%s"' % down_revision if down_revision else None}


def upgrade() -> None:
    ${upgrades if upgrades else "pass"}
