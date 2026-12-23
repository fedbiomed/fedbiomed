# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

"""First SQLite schema: the tables of the node, the researcher, the jobs and the GUI."""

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
        "Channels",
        sa.Column("distant_node_id", sa.String(), nullable=False),
        sa.Column("local_key", sa.LargeBinary(), nullable=False),
        sa.Column("n2n_channel_version", sa.String(), nullable=False),
        sa.PrimaryKeyConstraint("distant_node_id"),
    )
    op.create_table(
        "Dlbs",
        sa.Column("dlb_id", sa.String(), nullable=False),
        sa.Column("content", sa.JSON(), nullable=False),
        sa.PrimaryKeyConstraint("dlb_id"),
    )
    op.create_table(
        "Dlps",
        sa.Column("dlp_id", sa.String(), nullable=False),
        sa.Column("dlp_name", sa.String(), nullable=False),
        sa.Column(
            "target_dataset_type",
            sa.Enum(
                "csv",
                "images",
                "default",
                "mednist",
                "medical-folder",
                "custom",
                "nipoppy",
                "none",
                native_enum=False,
                create_constraint=True,
                name="ck_Dlps_target_dataset_type",
            ),
            nullable=False,
        ),
        sa.Column("loading_blocks", sa.JSON(), nullable=False),
        sa.Column("key_paths", sa.JSON(), nullable=False),
        sa.PrimaryKeyConstraint("dlp_id"),
        sa.UniqueConstraint("dlp_name", name="uq_Dlps_dlp_name"),
    )
    op.create_table(
        "Jobs",
        sa.Column("job_id", sa.String(), nullable=False),
        sa.Column("kind", sa.String(), nullable=False),
        sa.Column("queue", sa.String(), nullable=False),
        sa.Column(
            "status",
            sa.Enum(
                "QUEUED",
                "RUNNING",
                "SUCCEEDED",
                "FAILED",
                "CANCELLED",
                "INTERRUPTED",
                native_enum=False,
                create_constraint=True,
                name="ck_Jobs_status",
            ),
            nullable=False,
        ),
        sa.Column("request_id", sa.String(), nullable=True),
        sa.Column("owner_id", sa.String(), nullable=True),
        sa.Column("experiment_id", sa.String(), nullable=True),
        sa.Column("meta", sa.JSON(), nullable=True),
        sa.Column("progress", sa.JSON(), nullable=True),
        sa.Column("workspace", sa.String(), nullable=True),
        sa.Column("payload_path", sa.String(), nullable=True),
        sa.Column("result_path", sa.String(), nullable=True),
        sa.Column("error", sa.String(), nullable=True),
        sa.Column("cancel_requested_at", sa.String(), nullable=True),
        sa.Column("cancel_source", sa.String(), nullable=True),
        sa.Column("cancel_reason", sa.String(), nullable=True),
        sa.Column("worker_id", sa.String(), nullable=True),
        sa.Column("created_at", sa.String(), nullable=False),
        sa.Column("started_at", sa.String(), nullable=True),
        sa.Column("finished_at", sa.String(), nullable=True),
        sa.Column("job_version", sa.String(), nullable=False),
        sa.PrimaryKeyConstraint("job_id"),
    )
    op.create_index("ix_Jobs_queue_status", "Jobs", ["queue", "status"])
    op.create_index("ix_Jobs_request_id", "Jobs", ["request_id"])
    op.create_index("ix_Jobs_status", "Jobs", ["status"])
    op.create_table(
        "NodeConnectionStates",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("node_id", sa.String(), nullable=False),
        sa.Column("state", sa.String(), nullable=False),
        sa.Column("host", sa.String(), nullable=False),
        sa.Column("port", sa.String(), nullable=False),
        sa.Column("researcher_id", sa.String(), nullable=True),
        sa.Column("mtls", sa.Boolean(), nullable=True),
        sa.Column("identity_verified", sa.Boolean(), nullable=True),
        sa.Column("operation", sa.String(), nullable=True),
        sa.Column("reason", sa.String(), nullable=True),
        sa.Column("certificate", sa.JSON(), nullable=True),
        sa.Column("started_at", sa.String(), nullable=True),
        sa.Column("updated_at", sa.String(), nullable=True),
        sa.Column("last_error", sa.String(), nullable=True),
        sa.Column("last_error_at", sa.String(), nullable=True),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_table(
        "NodeProcessStates",
        sa.Column("node_id", sa.String(), nullable=False),
        sa.Column("node_name", sa.String(), nullable=False),
        sa.Column("state", sa.String(), nullable=False),
        sa.Column("action", sa.String(), nullable=False),
        sa.Column("pid", sa.Integer(), nullable=False),
        sa.Column("reason", sa.String(), nullable=True),
        sa.Column("actor", sa.JSON(), nullable=True),
        sa.Column("updated_at", sa.String(), nullable=True),
        sa.Column("started_at", sa.String(), nullable=True),
        sa.Column("stopped_at", sa.String(), nullable=True),
        sa.Column("exit_code", sa.Integer(), nullable=True),
        sa.Column("node_args", sa.JSON(), nullable=True),
        sa.Column("background", sa.Boolean(), nullable=True),
        sa.PrimaryKeyConstraint("node_id"),
    )
    op.create_table(
        "NodeStates",
        sa.Column("state_id", sa.String(), nullable=False),
        sa.Column("experiment_id", sa.String(), nullable=False),
        sa.Column("version_node_id", sa.String(), nullable=False),
        sa.Column("state_entries", sa.JSON(), nullable=False),
        sa.PrimaryKeyConstraint("state_id"),
    )
    op.create_table(
        "UserRequests",
        sa.Column("request_id", sa.String(), nullable=False),
        sa.Column("user_email", sa.String(), nullable=False),
        sa.Column("password_hash", sa.String(), nullable=False),
        sa.Column("user_name", sa.String(), nullable=False),
        sa.Column("user_surname", sa.String(), nullable=False),
        sa.Column("user_role", sa.Integer(), nullable=False),
        sa.Column(
            "request_status",
            sa.Enum(
                "NEW",
                "REJECTED",
                native_enum=False,
                create_constraint=True,
                name="ck_UserRequests_request_status",
            ),
            nullable=False,
        ),
        sa.Column("creation_date", sa.String(), nullable=False),
        sa.CheckConstraint("user_role IN (1, 2)", name="ck_UserRequests_user_role"),
        sa.PrimaryKeyConstraint("request_id"),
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
    op.create_table(
        "TrainingPlans",
        sa.Column("training_plan_id", sa.String(), nullable=False),
        sa.Column("name", sa.String(), nullable=False),
        sa.Column("description", sa.String(), nullable=False),
        sa.Column("hash", sa.String(), nullable=False),
        sa.Column("algorithm", sa.String(), nullable=False),
        sa.Column("training_plan", sa.String(), nullable=False),
        sa.Column(
            "training_plan_type",
            sa.Enum(
                "requested",
                "registered",
                native_enum=False,
                create_constraint=True,
                name="ck_TrainingPlans_training_plan_type",
            ),
            nullable=False,
        ),
        sa.Column(
            "training_plan_status",
            sa.Enum(
                "Approved",
                "Rejected",
                "Pending",
                native_enum=False,
                create_constraint=True,
                name="ck_TrainingPlans_training_plan_status",
            ),
            nullable=False,
        ),
        sa.Column("date_registered", sa.String(), nullable=False),
        sa.Column("date_last_action", sa.String(), nullable=True),
        sa.Column("researcher_id", sa.String(), nullable=True),
        sa.Column("notes", sa.String(), nullable=True),
        sa.PrimaryKeyConstraint("training_plan_id"),
        sa.UniqueConstraint("hash", name="uq_TrainingPlans_hash"),
        sa.UniqueConstraint("name", name="uq_TrainingPlans_name"),
    )
    op.create_table(
        "Users",
        sa.Column("user_id", sa.String(), nullable=False),
        sa.Column("user_email", sa.String(), nullable=False),
        sa.Column("password_hash", sa.String(), nullable=False),
        sa.Column("user_name", sa.String(), nullable=False),
        sa.Column("user_surname", sa.String(), nullable=False),
        sa.Column("user_role", sa.Integer(), nullable=False),
        sa.Column("creation_date", sa.String(), nullable=False),
        sa.Column("last_login", sa.String(), nullable=True),
        sa.CheckConstraint("user_role IN (1, 2)", name="ck_Users_user_role"),
        sa.PrimaryKeyConstraint("user_id"),
        sa.UniqueConstraint("user_email", name="uq_Users_user_email"),
    )
    op.create_table(
        "Datasets",
        sa.Column("dataset_id", sa.String(), nullable=False),
        sa.Column("name", sa.String(), nullable=False),
        sa.Column(
            "data_type",
            sa.Enum(
                "csv",
                "images",
                "default",
                "mednist",
                "medical-folder",
                "custom",
                "nipoppy",
                "none",
                native_enum=False,
                create_constraint=True,
                name="ck_Datasets_data_type",
            ),
            nullable=False,
        ),
        sa.Column("tags", sa.JSON(), nullable=False),
        sa.Column("description", sa.String(), nullable=False),
        sa.Column("path", sa.String(), nullable=False),
        sa.Column("shape", sa.JSON(), nullable=True),
        sa.Column("dtypes", sa.JSON(), nullable=True),
        sa.Column("dataset_parameters", sa.JSON(), nullable=True),
        sa.Column("dlp_id", sa.String(), nullable=True),
        sa.ForeignKeyConstraint(["dlp_id"], ["Dlps.dlp_id"], name="fk_Datasets_dlp_id"),
        sa.PrimaryKeyConstraint("dataset_id"),
    )
    op.create_table(
        "JobEvents",
        sa.Column("event_id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("topic", sa.String(), nullable=False),
        sa.Column("job_id", sa.String(), nullable=True),
        sa.Column("data", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.String(), nullable=False),
        sa.ForeignKeyConstraint(
            ["job_id"],
            ["Jobs.job_id"],
            ondelete="CASCADE",
            name="fk_JobEvents_job_id",
        ),
        sa.PrimaryKeyConstraint("event_id"),
    )
    op.create_index("ix_JobEvents_job_id", "JobEvents", ["job_id"])
    op.create_table(
        "DynamicDatasets",
        sa.Column("dataset_id", sa.String(), nullable=False),
        sa.Column("path", sa.String(), nullable=False),
        sa.Column("researcher_id", sa.String(), nullable=False),
        sa.Column("experiment_id", sa.String(), nullable=False),
        sa.Column("processing_id", sa.String(), nullable=False),
        sa.Column("parent_dataset_id", sa.String(), nullable=True),
        sa.Column("parent_dynamic_id", sa.String(), nullable=True),
        sa.Column("shape", sa.JSON(), nullable=True),
        sa.Column("dtypes", sa.JSON(), nullable=True),
        sa.Column("name", sa.String(), nullable=True),
        sa.Column("tags", sa.JSON(), nullable=True),
        sa.Column(
            "data_type",
            sa.Enum(
                "csv",
                "images",
                "default",
                "mednist",
                "medical-folder",
                "custom",
                "nipoppy",
                "none",
                native_enum=False,
                create_constraint=True,
                name="ck_DynamicDatasets_data_type",
            ),
            nullable=True,
        ),
        sa.Column("description", sa.String(), nullable=True),
        sa.Column("dataset_parameters", sa.JSON(), nullable=True),
        sa.CheckConstraint(
            "(parent_dataset_id IS NULL) <> (parent_dynamic_id IS NULL)",
            name="ck_DynamicDatasets_one_parent",
        ),
        sa.ForeignKeyConstraint(
            ["parent_dataset_id"],
            ["Datasets.dataset_id"],
            name="fk_DynamicDatasets_parent_dataset_id",
        ),
        sa.ForeignKeyConstraint(
            ["parent_dynamic_id"],
            ["DynamicDatasets.dataset_id"],
            name="fk_DynamicDatasets_parent_dynamic_id",
        ),
        sa.PrimaryKeyConstraint("dataset_id"),
    )
    op.create_index(
        "ix_DynamicDatasets_parent_dataset_id", "DynamicDatasets", ["parent_dataset_id"]
    )
    op.create_index(
        "ix_DynamicDatasets_parent_dynamic_id", "DynamicDatasets", ["parent_dynamic_id"]
    )
