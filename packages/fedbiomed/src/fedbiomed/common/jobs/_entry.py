# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

"""ORM models of the job tables: `Jobs` (one row per job) and `JobEvents` (timeline)."""

import uuid
from typing import Any

from sqlalchemy import JSON, ForeignKey, Index
from sqlalchemy.orm import Mapped, mapped_column

from fedbiomed.common.constants import JOB_PREFIX, __job_version__, _BaseEnum
from fedbiomed.common.db import DatabaseEntry, checked_enum, utc_iso


class JobStatus(_BaseEnum):
    """Lifecycle of a job.

    `QUEUED` → `RUNNING` → `SUCCEEDED` | `FAILED` | `CANCELLED`; a job left `QUEUED` or
    `RUNNING` by a stopped process becomes `INTERRUPTED` (or `CANCELLED` if flagged).
    """

    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    INTERRUPTED = "INTERRUPTED"

    @classmethod
    def terminal(cls) -> frozenset["JobStatus"]:
        """Statuses a job never leaves."""
        return frozenset({cls.SUCCEEDED, cls.FAILED, cls.CANCELLED, cls.INTERRUPTED})

    @classmethod
    def active(cls) -> frozenset["JobStatus"]:
        """Statuses of a job not finished yet."""
        return frozenset({cls.QUEUED, cls.RUNNING})


class JobEntry(DatabaseEntry):
    """A job: one execution of a request, also its entry in its queue."""

    # TODO: Some fields are not used yet, but will be useful
    # for the job engine and the workers. If not used at the end of the
    # development, they will be removed.
    __tablename__ = "Jobs"
    __table_args__ = (Index("ix_Jobs_queue_status", "queue", "status"),)
    # Workers and the loop poll the table: log writes only
    __security_log__ = DatabaseEntry.SecurityLog.WRITES

    job_id: Mapped[str] = mapped_column(
        primary_key=True, default_factory=lambda: f"{JOB_PREFIX}{uuid.uuid4()}"
    )
    # Route key: which job class runs it
    kind: Mapped[str]
    # Lane (queue) whose workers run it
    queue: Mapped[str] = mapped_column(default="default")
    status: Mapped[str] = mapped_column(
        checked_enum(JobStatus), index=True, default=JobStatus.QUEUED.value
    )
    request_id: Mapped[str | None] = mapped_column(index=True, default=None)
    # Who submitted it: researcher id on the node, API user on the server
    owner_id: Mapped[str | None] = mapped_column(default=None)
    experiment_id: Mapped[str | None] = mapped_column(default=None)
    # Small summary for listings
    meta: Mapped[dict[str, Any] | None] = mapped_column(JSON, default=None)
    # Last progress reported by the job
    progress: Mapped[dict[str, Any] | None] = mapped_column(JSON, default=None)
    workspace: Mapped[str | None] = mapped_column(default=None)
    payload_path: Mapped[str | None] = mapped_column(default=None)
    result_path: Mapped[str | None] = mapped_column(default=None)
    error: Mapped[str | None] = mapped_column(default=None)
    cancel_requested_at: Mapped[str | None] = mapped_column(default=None)
    cancel_source: Mapped[str | None] = mapped_column(default=None)
    cancel_reason: Mapped[str | None] = mapped_column(default=None)
    # `pid:thread` of the worker that claimed it
    worker_id: Mapped[str | None] = mapped_column(default=None)
    created_at: Mapped[str] = mapped_column(default_factory=utc_iso)
    started_at: Mapped[str | None] = mapped_column(default=None)
    finished_at: Mapped[str | None] = mapped_column(default=None)
    # Format of the stored payload
    job_version: Mapped[str] = mapped_column(
        default_factory=lambda: str(__job_version__)
    )


class JobEventEntry(DatabaseEntry):
    """Event of a job's timeline, or a global one when `job_id` is not set."""

    __tablename__ = "JobEvents"
    # High volume: not in the security log
    __security_log__ = DatabaseEntry.SecurityLog.NONE

    event_id: Mapped[int] = mapped_column(
        primary_key=True, autoincrement=True, init=False
    )
    topic: Mapped[str]
    # Removed with its job
    job_id: Mapped[str | None] = mapped_column(
        ForeignKey("Jobs.job_id", ondelete="CASCADE"), index=True, default=None
    )
    data: Mapped[dict[str, Any] | None] = mapped_column(JSON, default=None)
    created_at: Mapped[str] = mapped_column(default_factory=utc_iso)
