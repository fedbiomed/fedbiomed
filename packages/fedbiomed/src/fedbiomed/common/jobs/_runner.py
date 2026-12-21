# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

"""Execution of one job, and recording of its outcome."""

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Callable, ContextManager, Optional

from fedbiomed.common.jobs._context import (
    _CURRENT,
    CancelToken,
    JobContext,
    Publisher,
)
from fedbiomed.common.jobs._entry import JobStatus
from fedbiomed.common.jobs._router import JobRouter
from fedbiomed.common.jobs._store import JobStore
from fedbiomed.common.jobs._topics import JobTopic
from fedbiomed.common.logger import logger

Wrap = Callable[[dict], ContextManager]


@dataclass
class JobOutcome:
    """How a job ended.

    `result` is what the job type returned; `recorded` is False when the job had
    already been ended by someone else (e.g. interrupted at shutdown).
    """

    job_id: str
    status: JobStatus
    result: Any = None
    error: Optional[str] = None
    recorded: bool = True


def store_publisher(store: JobStore) -> Publisher:
    """Returns a publisher writing events straight to `store`."""

    def publish(topic: str, data: Optional[dict] = None, job: Optional[dict] = None):
        job_id = job.get("job_id") if job else None
        try:
            store.add_events([{"topic": topic, "job_id": job_id, "data": data}])
            if topic == JobTopic.PROGRESS and job_id is not None:
                store.update(job_id, {JobStatus.RUNNING}, progress=data)
        except Exception as e:
            logger.error(f"Job event {topic} of {job_id} not recorded: {e}")

    return publish


def publish_status(
    publish: Publisher, job: dict, status: JobStatus, error: Optional[str] = None
) -> None:
    """Publishes the status of `job`."""
    data = {"status": status.value}
    if error is not None:
        data["error"] = error
    publish(JobTopic.STATUS, data, job)


class JobRunner:
    """Runs one job with its job type and records how it ended."""

    def __init__(
        self,
        store: JobStore,
        router: JobRouter,
        *,
        publish: Optional[Publisher] = None,
        wrap: Optional[Wrap] = None,
    ) -> None:
        """Initialize.

        Args:
            store: Store of the jobs.
            router: Job types by kind.
            publish: Publisher of job events; writes to `store` if None.
            wrap: Context manager factory entered around `run`, given the job's row.
        """
        self._store = store
        self._router = router
        self._publish = publish or store_publisher(store)
        self._wrap = wrap or (lambda job: nullcontext())

    def execute(self, job: dict, token: CancelToken) -> JobOutcome:
        """Runs a `RUNNING` job, then ends it.

        A `BaseException` that is not an `Exception` ends the job `INTERRUPTED` and
        is re-raised.
        """
        job_id = job["job_id"]
        job_type = None
        result = error = None
        raised = False
        ctx_token = None
        try:
            job_type = self._router.get(job["kind"])
            ctx = JobContext(
                job=job,
                workspace=self._store.workspace(job_id),
                workdir=self._store.workdir(job_id),
                cancel_token=token,
                _publish=self._publish,
            )
            ctx_token = _CURRENT.set(ctx)
            request = job_type.decode(self._store.load_payload(job))
            with self._wrap(job):
                result = job_type.run(ctx, request)
        except Exception as e:
            raised, error = True, str(e) or type(e).__name__
        except BaseException as e:
            self._finish(job, JobStatus.INTERRUPTED, error=f"Interrupted: {e!r}")
            raise
        finally:
            if ctx_token is not None:
                _CURRENT.reset(ctx_token)

        stored = None
        if token.is_cancelled():
            # Wins even when the job swallowed the cancel
            status, result, error = JobStatus.CANCELLED, None, token.message()
        elif raised:
            status, result = JobStatus.FAILED, None
        else:
            try:
                error = job_type.error_of(result)
                status = JobStatus.SUCCEEDED if error is None else JobStatus.FAILED
                stored = job_type.encode_result(result) if result is not None else None
            except Exception as e:
                status, result, error = JobStatus.FAILED, None, str(e)

        return self._finish(job, status, result, stored=stored, error=error)

    def _finish(
        self,
        job: dict,
        status: JobStatus,
        result: Any = None,
        *,
        stored: Any = None,
        error: Optional[str] = None,
    ) -> JobOutcome:
        """Ends the job with `stored` as its saved result, and publishes its status."""
        job_id = job["job_id"]
        try:
            recorded = self._store.finish(job_id, status, result=stored, error=error)
        except Exception as e:
            if stored is None:
                raise
            logger.error(f"Result of job {job_id} not saved: {e}")
            status, result, error = JobStatus.FAILED, None, f"Result not saved: {e}"
            recorded = self._store.finish(job_id, status, error=error)
        if recorded:
            publish_status(self._publish, job, status, error)
        return JobOutcome(job_id, status, result, error, recorded)
