# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

"""
ORM models of the node database tables.

Each `*Entry` class maps a table; an instance is one row of it.
"""

import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from sqlalchemy import JSON, CheckConstraint, Enum, ForeignKey
from sqlalchemy.orm import Mapped, mapped_column, relationship, validates

from fedbiomed.common.constants import (
    DatasetTypes,
    ErrorNumbers,
    TrainingPlanApprovalStatus,
    TrainingPlanStatus,
    _BaseEnum,
)
from fedbiomed.common.db import DatabaseEntry
from fedbiomed.common.exceptions import FedbiomedError


def _checked_enum(values: type[_BaseEnum]) -> Enum:
    """Column type holding a value of `values`, checked by SQLite."""
    return Enum(*values.list(), native_enum=False, create_constraint=True)


def utc_iso(moment: Optional[datetime] = None) -> str:
    """Value of a date column: `moment`, or now, in UTC ISO-8601 to the second.

    The values compare in time order, so date columns are sorted and compared as text.
    """
    moment = datetime.now(timezone.utc) if moment is None else moment
    return (
        moment.astimezone(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


class DatasetEntry(DatabaseEntry):
    """Dataset registered on the node."""

    __tablename__ = "Datasets"

    dataset_id: Mapped[str] = mapped_column(
        primary_key=True, default_factory=lambda: f"dataset_{uuid.uuid4()}"
    )
    name: Mapped[str]
    data_type: Mapped[str] = mapped_column(_checked_enum(DatasetTypes))
    tags: Mapped[list[str]] = mapped_column(JSON)
    description: Mapped[str]
    path: Mapped[str]
    # Not set for custom datasets, which define their own shape and types
    shape: Mapped[dict[str, Any] | None] = mapped_column(JSON, default=None)
    dtypes: Mapped[dict[str, str] | None] = mapped_column(JSON, default=None)
    dataset_parameters: Mapped[dict[str, Any] | None] = mapped_column(
        JSON, default=None
    )
    # A data loading plan used by a dataset cannot be deleted
    dlp_id: Mapped[str | None] = mapped_column(ForeignKey("Dlps.dlp_id"), default=None)
    # Let the session insert the plan before a dataset using it
    dlp: Mapped["DlpEntry | None"] = relationship(init=False, repr=False)

    @validates("tags")
    def _validate_tags(self, _key: str, tags: list[str]) -> list[str]:
        # Searches and tag conflicts compare tags as sets of strings
        if not (isinstance(tags, list) and all(isinstance(tag, str) for tag in tags)):
            raise FedbiomedError(
                f"{ErrorNumbers.FB632.value}: Invalid data input for Dataset.tags: "
                f"expected a list of strings, got {tags!r}"
            )
        return tags


class DynamicDatasetEntry(DatabaseEntry):
    """Dataset produced by a processing job from a parent dataset.

    The parent is a `DatasetEntry` (`parent_dataset_id`) or another
    `DynamicDatasetEntry` (`parent_dynamic_id`): exactly one is set. A dataset with
    derived datasets cannot be deleted before them.
    """

    __tablename__ = "DynamicDatasets"
    __table_args__ = (
        CheckConstraint("(parent_dataset_id IS NULL) <> (parent_dynamic_id IS NULL)"),
    )

    dataset_id: Mapped[str] = mapped_column(
        primary_key=True, default_factory=lambda: f"dynamic_dataset_{uuid.uuid4()}"
    )
    path: Mapped[str]
    researcher_id: Mapped[str]
    experiment_id: Mapped[str]
    processing_id: Mapped[str]
    parent_dataset_id: Mapped[str | None] = mapped_column(
        ForeignKey("Datasets.dataset_id"), index=True, default=None
    )
    parent_dynamic_id: Mapped[str | None] = mapped_column(
        ForeignKey("DynamicDatasets.dataset_id"), index=True, default=None
    )
    # Let the session insert the parent dataset before the datasets derived
    # from it
    parent_dataset: Mapped["DatasetEntry | None"] = relationship(init=False, repr=False)
    shape: Mapped[dict[str, Any] | None] = mapped_column(JSON, default=None)
    dtypes: Mapped[dict[str, str] | None] = mapped_column(JSON, default=None)
    name: Mapped[str | None] = mapped_column(default=None)
    tags: Mapped[list[str] | None] = mapped_column(JSON, default=None)
    data_type: Mapped[str | None] = mapped_column(
        _checked_enum(DatasetTypes), default=None
    )
    description: Mapped[str | None] = mapped_column(default=None)
    dataset_parameters: Mapped[dict[str, Any] | None] = mapped_column(
        JSON, default=None
    )


class DlpEntry(DatabaseEntry):
    """Data loading plan: the loading blocks applied to a type of dataset."""

    __tablename__ = "Dlps"

    dlp_id: Mapped[str] = mapped_column(primary_key=True)
    dlp_name: Mapped[str] = mapped_column(unique=True)
    target_dataset_type: Mapped[str] = mapped_column(_checked_enum(DatasetTypes))
    loading_blocks: Mapped[dict[str, str]] = mapped_column(JSON)
    key_paths: Mapped[dict[str, list[str]]] = mapped_column(JSON)

    @validates("dlp_name")
    def _validate_dlp_name(self, _key: str, dlp_name: str) -> str:
        # Typed by GUI users, so refused with a readable message
        if len(dlp_name) < 4:
            raise FedbiomedError(
                f"{ErrorNumbers.FB316.value}: Cannot save data loading plan, "
                "DLP name needs to have at least 4 characters."
            )
        return dlp_name


class DlbEntry(DatabaseEntry):
    """Data loading block, referenced by `DlpEntry.loading_blocks`.

    Each block type serializes its own fields, so the block is stored as its
    serialized form (`DataLoadingBlock.serialize`).
    """

    __tablename__ = "Dlbs"

    dlb_id: Mapped[str] = mapped_column(primary_key=True)
    content: Mapped[dict[str, Any]] = mapped_column(JSON)


class ChannelEntry(DatabaseEntry):
    """Key of the local end of a channel to another node."""

    __tablename__ = "ChannelManager"
    __sensitive_fields__ = ("local_key",)

    distant_node_id: Mapped[str] = mapped_column(primary_key=True)
    local_key: Mapped[bytes]
    n2n_channel_version: Mapped[str]


class TrainingPlanEntry(DatabaseEntry):
    """Training plan registered on the node, with its approval status.

    A plan is recognised by the hash of its minified source, so two plans cannot share it.
    """

    __tablename__ = "TrainingPlans"
    # Reads are polled by the GUI and done for each training request
    __security_log__ = DatabaseEntry.SecurityLog.WRITES

    training_plan_id: Mapped[str] = mapped_column(
        primary_key=True, default_factory=lambda: f"training_plan_{uuid.uuid4()}"
    )
    name: Mapped[str] = mapped_column(unique=True, default=None)
    description: Mapped[str]
    hash: Mapped[str] = mapped_column(unique=True)
    algorithm: Mapped[str]
    # Source code of the plan
    training_plan: Mapped[str]
    training_plan_type: Mapped[str] = mapped_column(_checked_enum(TrainingPlanStatus))
    training_plan_status: Mapped[str] = mapped_column(
        _checked_enum(TrainingPlanApprovalStatus)
    )
    # UTC ISO-8601 strings, which compare in time order
    date_registered: Mapped[str]
    date_last_action: Mapped[str | None] = mapped_column(default=None)
    researcher_id: Mapped[str | None] = mapped_column(default=None)
    notes: Mapped[str | None] = mapped_column(default=None)

    def __post_init__(self):
        # A plan built without a name, as a researcher's request, is named after its id
        if self.name is None:
            self.name = self.training_plan_id


class NodeStateEntry(DatabaseEntry):
    """State a node keeps from one round, or processing step, to the next of an experiment."""

    __tablename__ = "Node_states"

    state_id: Mapped[str] = mapped_column(primary_key=True)
    experiment_id: Mapped[str]
    version_node_id: Mapped[str]
    # Saved by each caller, which reads it back: round or processing step content
    state_entries: Mapped[dict[str, Any]] = mapped_column(JSON)


class NodeProcessStateEntry(DatabaseEntry):
    """State of the node process, as last set by the CLI or the GUI that manages it."""

    __tablename__ = "NodeProcessState"
    # Reads are polled by the GUI; writes record who started or stopped the node
    __security_log__ = DatabaseEntry.SecurityLog.WRITES

    node_id: Mapped[str] = mapped_column(primary_key=True)
    node_name: Mapped[str]
    # A `NodeProcessManager.State` value
    state: Mapped[str]
    action: Mapped[str]
    pid: Mapped[int]
    reason: Mapped[str | None] = mapped_column(default=None)
    actor: Mapped[dict[str, Any] | None] = mapped_column(JSON, default=None)
    # UTC ISO-8601 strings, which compare in time order
    updated_at: Mapped[str | None] = mapped_column(default=None)
    started_at: Mapped[str | None] = mapped_column(default=None)
    stopped_at: Mapped[str | None] = mapped_column(default=None)
    exit_code: Mapped[int | None] = mapped_column(default=None)
    node_args: Mapped[dict[str, Any] | None] = mapped_column(JSON, default=None)
    background: Mapped[bool | None] = mapped_column(default=None)


class NodeConnectionStateEntry(DatabaseEntry):
    """State of the node's channel to the researcher, as the node observed it.

    Each change adds a row: the newest is the current state, the others its history.
    `certificate` carries the peer certificate's audit fields, never key material.
    """

    __tablename__ = "NodeConnectionState"
    # Reads are polled by the GUI and on each retry to reach the researcher
    __security_log__ = DatabaseEntry.SecurityLog.WRITES

    id: Mapped[int] = mapped_column(primary_key=True, init=False)
    node_id: Mapped[str]
    # A `ClientStatus` name, lowercase
    state: Mapped[str]
    host: Mapped[str]
    port: Mapped[str]
    researcher_id: Mapped[str | None] = mapped_column(default=None)
    mtls: Mapped[bool | None] = mapped_column(default=None)
    identity_verified: Mapped[bool | None] = mapped_column(default=None)
    operation: Mapped[str | None] = mapped_column(default=None)
    reason: Mapped[str | None] = mapped_column(default=None)
    certificate: Mapped[dict[str, str] | None] = mapped_column(JSON, default=None)
    # UTC ISO-8601 strings, which compare in time order
    started_at: Mapped[str | None] = mapped_column(default=None)
    updated_at: Mapped[str | None] = mapped_column(default=None)
    last_error: Mapped[str | None] = mapped_column(default=None)
    last_error_at: Mapped[str | None] = mapped_column(default=None)
