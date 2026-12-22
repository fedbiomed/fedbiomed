# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

"""Persistence of jobs: `Jobs` and `JobEvents` rows, and each job's files."""

import os
import shutil
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable, List, Optional, Union

from sqlalchemy import delete, literal_column, select, update

from fedbiomed.common.constants import JOB_PREFIX, ErrorNumbers, __job_version__
from fedbiomed.common.db import get_database, utc_iso
from fedbiomed.common.exceptions import FedbiomedTaskQueueError
from fedbiomed.common.jobs._entry import JobEntry, JobEventEntry, JobStatus
from fedbiomed.common.serializer import Serializer
from fedbiomed.common.utils import raise_for_version_compatibility

# Insertion order: `created_at` is to the second
_ROWID = literal_column("Jobs.rowid")

StatusArg = Union[JobStatus, str]


def _status(value: StatusArg) -> JobStatus:
    """The `JobStatus` of `value`, given as a status or its value."""
    try:
        return JobStatus(value.value if isinstance(value, JobStatus) else value)
    except ValueError as e:
        raise FedbiomedTaskQueueError(
            f"{ErrorNumbers.FB603.value}: Unknown job status {value!r}"
        ) from e


def _values(statuses: Iterable[StatusArg]) -> List[str]:
    """Column values of `statuses`."""
    return [_status(s).value for s in statuses]


class JobStore:
    """Keeps jobs in the component's database and their files in `jobs_dir`.

    Each public method runs in one transaction of the database, so several stores,
    in this process or in others (CLI, GUI), can share the same file.

    Files of a job, under `<jobs_dir>/<job_id>/`:
        - `request.mpk`: the payload, deleted when the job ends;
        - `work/`: scratch directory, deleted when the job ends;
        - `result.mpk`: the result, kept until the job is purged.
    """

    # Tables this manager owns; the only ones it reads or writes
    MODELS = (JobEntry, JobEventEntry)

    REQUEST_FILE = "request.mpk"
    RESULT_FILE = "result.mpk"
    WORK_DIR = "work"

    # Columns `update` may change
    UPDATABLE = frozenset(
        {
            "status",
            "meta",
            "progress",
            "result_path",
            "error",
            "cancel_requested_at",
            "cancel_source",
            "cancel_reason",
            "worker_id",
            "started_at",
            "finished_at",
        }
    )

    def __init__(self, db_path: str, jobs_dir: str):
        """Initialize with the component's database, creating the missing tables.

        Args:
            db_path: Path of the component's database file, as in its config.
            jobs_dir: Directory holding one workspace per job.
        """
        self._database = get_database(db_path)
        self._database.create_tables(self.MODELS)
        self._jobs_dir = os.path.abspath(jobs_dir)

    # Files

    def workspace(self, job_id: str) -> str:
        """Returns the path of the workspace of `job_id` (not created)."""
        if (
            not isinstance(job_id, str)
            or not job_id.startswith(JOB_PREFIX)
            or os.path.basename(job_id) != job_id
        ):
            raise FedbiomedTaskQueueError(
                f"{ErrorNumbers.FB603.value}: Invalid job id {job_id!r}"
            )
        return os.path.join(self._jobs_dir, job_id)

    def workdir(self, job_id: str) -> str:
        """Returns the scratch directory of `job_id`, created if needed."""
        path = os.path.join(self.workspace(job_id), self.WORK_DIR)
        os.makedirs(path, mode=0o700, exist_ok=True)
        return path

    def _clean_inputs(self, workspace: Optional[str]) -> None:
        """Deletes the payload and scratch files of a finished job."""
        if not workspace:
            return
        try:
            os.remove(os.path.join(workspace, self.REQUEST_FILE))
        except FileNotFoundError:
            pass
        shutil.rmtree(os.path.join(workspace, self.WORK_DIR), ignore_errors=True)

    # Jobs

    def create(
        self,
        kind: str,
        payload: Any = None,
        *,
        status: StatusArg = JobStatus.QUEUED,
        queue: str = "default",
        request_id: Optional[str] = None,
        owner_id: Optional[str] = None,
        experiment_id: Optional[str] = None,
        meta: Optional[dict] = None,
    ) -> dict:
        """Records a new job, with its workspace and payload file.

        Args:
            kind: Route key of the job type that runs it.
            payload: Request the job runs, saved to `request.mpk` if not None.
            status: `QUEUED`, or `RUNNING` for a job run at once by its caller.
            queue: Lane whose workers run it.
            request_id: Id of the request the job answers.
            owner_id: Who submitted it.
            experiment_id: Experiment it belongs to.
            meta: Small summary for listings.

        Returns:
            The new job's row.

        Raises:
            FedbiomedTaskQueueError: `status` is not `QUEUED` or `RUNNING`.
        """
        status = _status(status)
        if status not in JobStatus.active():
            raise FedbiomedTaskQueueError(
                f"{ErrorNumbers.FB603.value}: A job is created QUEUED or RUNNING, "
                f"not {status.value}"
            )

        entry = JobEntry(
            kind=kind,
            queue=queue,
            status=status.value,
            request_id=request_id,
            owner_id=owner_id,
            experiment_id=experiment_id,
            meta=meta,
        )
        workspace = self.workspace(entry.job_id)
        entry.workspace = workspace
        if status == JobStatus.RUNNING:
            entry.started_at = entry.created_at

        os.makedirs(self._jobs_dir, exist_ok=True)
        os.mkdir(workspace, mode=0o700)
        try:
            if payload is not None:
                entry.payload_path = os.path.join(workspace, self.REQUEST_FILE)
                Serializer.dump(payload, entry.payload_path)
            with self._database.transaction() as session:
                session.add(entry)
                job = entry.to_dict()
        except BaseException:
            shutil.rmtree(workspace, ignore_errors=True)
            raise

        return job

    def claim(
        self, worker_id: str, queues: Optional[List[str]] = None
    ) -> Optional[dict]:
        """Takes the oldest queued job, not flagged for cancel, and marks it running.

        Atomic across threads and processes: a job is claimed once.

        Args:
            worker_id: Id of the claiming worker, saved in the row.
            queues: Queues to take the job from; all if None.

        Returns:
            The claimed job's row, or None if no job is waiting.
        """
        stmt = select(JobEntry).where(
            JobEntry.status == JobStatus.QUEUED.value,
            JobEntry.cancel_requested_at.is_(None),
        )
        if queues is not None:
            stmt = stmt.where(JobEntry.queue.in_(queues))
        stmt = stmt.order_by(JobEntry.created_at, _ROWID).limit(1)

        with self._database.transaction() as session:
            entry = session.scalars(stmt).first()
            if entry is None:
                return None
            entry.status = JobStatus.RUNNING.value
            entry.started_at = utc_iso()
            entry.worker_id = worker_id
            return entry.to_dict()

    def update(self, job_id: str, expect: Iterable[StatusArg], **fields) -> bool:
        """Changes `fields` of a job, only if its status is one of `expect`.

        Args:
            job_id: Id of the job.
            expect: Statuses the job must have for the change to apply.
            **fields: Columns to change, among `UPDATABLE`.

        Returns:
            True if the job was changed.

        Raises:
            FedbiomedTaskQueueError: a field is not updatable.
        """
        unknown = set(fields) - self.UPDATABLE
        if unknown:
            raise FedbiomedTaskQueueError(
                f"{ErrorNumbers.FB603.value}: Job fields cannot be updated: "
                f"{sorted(unknown)}"
            )
        if "status" in fields:
            fields["status"] = _status(fields["status"]).value
        if not fields:
            return False

        with self._database.transaction() as session:
            result = session.execute(
                update(JobEntry)
                .where(
                    JobEntry.job_id == job_id,
                    JobEntry.status.in_(_values(expect)),
                )
                .values(**fields)
            )
            return result.rowcount > 0

    def finish(
        self,
        job_id: str,
        status: StatusArg,
        *,
        result: Any = None,
        error: Optional[str] = None,
    ) -> bool:
        """Ends an active job, saving its result, and deletes its input files.

        A job already ended is left unchanged (a late write).

        Args:
            job_id: Id of the job.
            status: Final status, a terminal one.
            result: Result, saved to `result.mpk` if not None.
            error: Failure text.

        Returns:
            True if the job was ended by this call.

        Raises:
            FedbiomedTaskQueueError: `status` is not terminal.
        """
        status = _status(status)
        if status not in JobStatus.terminal():
            raise FedbiomedTaskQueueError(
                f"{ErrorNumbers.FB603.value}: A job finishes with a terminal "
                f"status, not {status.value}"
            )

        workspace = self.workspace(job_id)
        result_path = None
        tmp_path = None
        if result is not None:
            # Written before the transaction: the lock is not held while serializing
            os.makedirs(workspace, mode=0o700, exist_ok=True)
            result_path = os.path.join(workspace, self.RESULT_FILE)
            tmp_path = f"{result_path}.tmp"
            Serializer.dump(result, tmp_path)

        try:
            with self._database.transaction() as session:
                entry = session.get(JobEntry, job_id)
                if entry is None or _status(entry.status) not in JobStatus.active():
                    return False
                entry.status = status.value
                entry.finished_at = utc_iso()
                entry.error = error
                entry.result_path = result_path
                if tmp_path is not None:
                    os.replace(tmp_path, result_path)
                    tmp_path = None
        finally:
            if tmp_path is not None:
                os.remove(tmp_path)

        self._clean_inputs(workspace)
        return True

    def request_cancel(
        self,
        job_id: Optional[str] = None,
        *,
        request_id: Optional[str] = None,
        owner_id: Optional[str] = None,
        source: str,
        reason: Optional[str] = None,
    ) -> Optional[dict]:
        """Flags an active job for cancellation; the first request is kept.

        Args:
            job_id: Id of the job; else `request_id` finds it.
            request_id: Id of the request the job answers.
            owner_id: If given, only a job of this owner is cancelled.
            source: Who asks, e.g. `researcher`, `node_cli`, `node_gui`.
            reason: Why.

        Returns:
            The job's row, or None if no active job matches.

        Raises:
            FedbiomedTaskQueueError: neither `job_id` nor `request_id` is given.
        """
        if job_id is None and request_id is None:
            raise FedbiomedTaskQueueError(
                f"{ErrorNumbers.FB603.value}: A job cancel needs a job id or a request id"
            )

        stmt = select(JobEntry).where(JobEntry.status.in_(_values(JobStatus.active())))
        if job_id is not None:
            stmt = stmt.where(JobEntry.job_id == job_id)
        if request_id is not None:
            stmt = stmt.where(JobEntry.request_id == request_id)
        if owner_id is not None:
            stmt = stmt.where(JobEntry.owner_id == owner_id)
        stmt = stmt.order_by(JobEntry.created_at.desc(), _ROWID.desc()).limit(1)

        with self._database.transaction() as session:
            entry = session.scalars(stmt).first()
            if entry is None:
                return None
            if entry.cancel_requested_at is None:
                entry.cancel_requested_at = utc_iso()
                entry.cancel_source = source
                entry.cancel_reason = reason
            return entry.to_dict()

    def pending_cancels(self) -> List[dict]:
        """Returns the active jobs flagged for cancellation."""
        with self._database.transaction() as session:
            entries = session.scalars(
                select(JobEntry)
                .where(
                    JobEntry.status.in_(_values(JobStatus.active())),
                    JobEntry.cancel_requested_at.is_not(None),
                )
                .order_by(JobEntry.created_at, _ROWID)
            )
            return [e.to_dict() for e in entries]

    def recover(self) -> List[dict]:
        """Ends the jobs a stopped process left active.

        They become `CANCELLED` if flagged for cancellation, else `INTERRUPTED`.
        Call it at start, before any job is submitted.

        Returns:
            The rows of the jobs ended.
        """
        now = utc_iso()
        with self._database.transaction() as session:
            entries = list(
                session.scalars(
                    select(JobEntry)
                    .where(JobEntry.status.in_(_values(JobStatus.active())))
                    .order_by(JobEntry.created_at, _ROWID)
                )
            )
            for entry in entries:
                if entry.cancel_requested_at is not None:
                    entry.status = JobStatus.CANCELLED.value
                else:
                    entry.error = (
                        f"Interrupted while {entry.status}: the process stopped"
                    )
                    entry.status = JobStatus.INTERRUPTED.value
                entry.finished_at = now
            jobs = [e.to_dict() for e in entries]

        for job in jobs:
            self._clean_inputs(job.get("workspace"))
        return jobs

    def get(self, job_id: str) -> Optional[dict]:
        """Returns the row of `job_id`, or None if there is none."""
        with self._database.transaction() as session:
            entry = session.get(JobEntry, job_id)
            return entry.to_dict() if entry is not None else None

    def list(
        self,
        status: Union[StatusArg, Iterable[StatusArg], None] = None,
        kind: Optional[str] = None,
        owner_id: Optional[str] = None,
        limit: Optional[int] = 100,
    ) -> List[dict]:
        """Returns jobs, newest first.

        Args:
            status: Only jobs with this status, or one of these statuses.
            kind: Only jobs of this kind.
            owner_id: Only jobs of this owner.
            limit: Maximum number of jobs; None for all.
        """
        stmt = select(JobEntry)
        if status is not None:
            statuses = [status] if isinstance(status, (str, JobStatus)) else status
            stmt = stmt.where(JobEntry.status.in_(_values(statuses)))
        if kind is not None:
            stmt = stmt.where(JobEntry.kind == kind)
        if owner_id is not None:
            stmt = stmt.where(JobEntry.owner_id == owner_id)
        stmt = stmt.order_by(JobEntry.created_at.desc(), _ROWID.desc())
        if limit is not None:
            stmt = stmt.limit(limit)

        with self._database.transaction() as session:
            return [e.to_dict() for e in session.scalars(stmt)]

    def load_payload(self, job: dict) -> Any:
        """Returns the payload of `job`, or None if it has none.

        Args:
            job: The job's row.

        Raises:
            FedbiomedVersionError: the payload was saved by an incompatible version.
        """
        raise_for_version_compatibility(
            job["job_version"],
            __job_version__,
            f"{ErrorNumbers.FB625.value}: Incompatible versions (found %s but "
            f"expected %s) for job job_id={job['job_id']} in table "
            f"{JobEntry.__tablename__}",
        )
        path = job.get("payload_path")
        return Serializer.load(path) if path else None

    def load_result(self, job_id: str) -> Any:
        """Returns the result of `job_id`, or None if it has none."""
        job = self.get(job_id)
        path = job.get("result_path") if job is not None else None
        return Serializer.load(path) if path else None

    # Events

    def add_events(self, events: List[dict]) -> List[int]:
        """Saves events: dicts with `topic`, and optionally `job_id`, `data`, `created_at`.

        Returns:
            The `event_id` of each saved event, in order.
        """
        if not events:
            return []
        with self._database.transaction() as session:
            entries = [JobEventEntry.from_dict(e) for e in events]
            session.add_all(entries)
            session.flush()
            return [e.event_id for e in entries]

    def events(
        self, job_id: Optional[str], after_id: Optional[int] = None
    ) -> List[dict]:
        """Returns the events of `job_id` (global events if None), oldest first.

        Args:
            job_id: Id of the job, or None for the events of no job.
            after_id: Only events after this `event_id`.
        """
        stmt = select(JobEventEntry).where(
            JobEventEntry.job_id.is_(None)
            if job_id is None
            else JobEventEntry.job_id == job_id
        )
        if after_id is not None:
            stmt = stmt.where(JobEventEntry.event_id > after_id)
        stmt = stmt.order_by(JobEventEntry.event_id)

        with self._database.transaction() as session:
            return [e.to_dict() for e in session.scalars(stmt)]

    # Retention

    def purge(self, older_than_days: int = 30) -> int:
        """Deletes the jobs that ended more than `older_than_days` ago.

        Their events, and rows of tables referencing `Jobs` with `ON DELETE CASCADE`,
        go with them, then their workspaces.

        Returns:
            The number of jobs deleted.
        """
        cutoff = utc_iso(datetime.now(timezone.utc) - timedelta(days=older_than_days))
        terminal = JobEntry.status.in_(_values(JobStatus.terminal()))
        with self._database.transaction() as session:
            rows = session.execute(
                select(JobEntry.job_id, JobEntry.workspace).where(
                    terminal, JobEntry.finished_at < cutoff
                )
            ).all()
            if rows:
                session.execute(
                    delete(JobEntry).where(
                        terminal,
                        JobEntry.finished_at < cutoff,
                    )
                )

        for _, workspace in rows:
            if workspace:
                shutil.rmtree(workspace, ignore_errors=True)
        return len(rows)
