# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

"""First SQLite schema: the certificates and secure aggregation elements."""

import sqlalchemy as sa
from alembic import op

revision = "1.0"
down_revision = None


def upgrade() -> None:
    op.create_table(
        "Certificates",
        sa.Column("component_id", sa.String(), nullable=False),
        sa.Column("certificate", sa.String(), nullable=False),
        sa.PrimaryKeyConstraint("component_id"),
    )
    op.create_table(
        "SecaggElements",
        sa.Column("secagg_id", sa.String(), nullable=False),
        sa.Column("secagg_version", sa.String(), nullable=False),
        sa.Column("secagg_elem", sa.Integer(), nullable=False),
        sa.Column("parties", sa.JSON(), nullable=False),
        sa.Column("experiment_id", sa.String(), nullable=False),
        sa.Column("context", sa.JSON(), nullable=False),
        sa.CheckConstraint(
            "secagg_elem IN (0, 1)", name="ck_SecaggElements_secagg_elem"
        ),
        sa.PrimaryKeyConstraint("secagg_id"),
    )
