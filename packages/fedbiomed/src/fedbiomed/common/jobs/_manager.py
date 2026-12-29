# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

"""Entry point of the job engine: submits, waits for, cancels and stops jobs."""

import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple, Type

from fedbiomed.common.constants import ErrorNumbers
from fedbiomed.common.exceptions import FedbiomedTaskQueueError
from fedbiomed.common.logger import logger

from ._context import CancelToken, cancel_message
from ._entry import JobStatus
from ._events import EventBus
from ._job import Job
from ._router import JobRouter
from ._runner import (
    JobOutcome,
    JobRunner,
    Wrap,
    publish_status,
    store_publisher,
)
from ._store import JobStore
from ._topics import JobTopic


class JobManager:
    """Runs jobs on worker threads, one pool per queue, and applies cancels.

    Jobs of a queue run on its `slots[queue]` worker threads. The loop (`serve` or
    `start`) applies cancels written by other processes and restarts dead workers.
    """

    def __init__(
        self,
        store: JobStore,
        router: JobRouter,
        *,
        events: Optional[EventBus] = None,
        slots: Optional[Dict[str, int]] = None,
        wrap: Optional[Wrap] = None,
        on_submitted: Optional[Callable[[dict], None]] = None,
        on_done: Optional[Callable[[dict, JobOutcome], None]] = None,
        poll_interval: float = 1.0,
    ) -> None:
        """Initialize.

        Args:
            store: Store of the jobs.
            router: Job classes by kind.
            events: Bus the job events go through; written straight to `store`
                if None. The manager does not close it.
            slots: Number of worker threads per queue; `{"default": 1}` if None.
            wrap: Context manager factory entered around each job, given its row.
            on_submitted: Called with the row of each submitted job.
            on_done: Called with the row and outcome of each job ended by a worker
                or cancelled while queued; not for interrupted jobs.
            poll_interval: Seconds between two loop ticks, and between two claims of
                an idle worker.
        """
        slots = {"default": 1} if slots is None else dict(slots)
        if not slots or any(not isinstance(n, int) or n < 1 for n in slots.values()):
            raise FedbiomedTaskQueueError(
                f"{ErrorNumbers.FB603.value}: Invalid job slots {slots!r}"
            )
        self._store = store
        self._router = router
        self._slots = slots
        self._on_submitted = on_submitted
        self._on_done = on_done
        self._poll_interval = poll_interval
        self._events = events
        self._publish = events.publish if events else store_publisher(store)
        self._runner = JobRunner(store, router, publish=self._publish, wrap=wrap)

        self._lock = threading.Lock()
        self._stopped = threading.Event()
        self._stop_reason: Optional[str] = None
        self._wake = {queue: threading.Event() for queue in slots}
        # Row and token of the jobs running in this process
        self._tokens: Dict[str, Tuple[dict, CancelToken]] = {}
        self._workers: Dict[str, threading.Thread] = {}
        # Events of the `wait` calls, by job id
        self._waiters: Dict[str, List[threading.Event]] = {}

    # Jobs

    def accepts(self, kind: str) -> bool:
        """Tells whether a job class is registered for `kind`."""
        return self._router.has(kind)

    def submit(
        self,
        kind: str,
        payload: Any,
        *,
        request_id: Optional[str] = None,
        owner_id: Optional[str] = None,
        experiment_id: Optional[str] = None,
    ) -> str:
        """Queues a job for the workers of its job class's queue.

        Args:
            kind: Job kind, routed to its job class.
            payload: Request of the job.
            request_id: Id of the request the job answers.
            owner_id: Who submits it.
            experiment_id: Experiment it belongs to.

        Returns:
            The job id.
        """
        self._raise_if_stopped()
        job_class = self._router.get(kind)
        if job_class.queue not in self._slots:
            raise FedbiomedTaskQueueError(
                f"{ErrorNumbers.FB603.value}: No worker for queue {job_class.queue!r} "
                f"of job kind {kind!r}"
            )
        job = self._create(
            job_class,
            payload,
            request_id=request_id,
            owner_id=owner_id,
            experiment_id=experiment_id,
        )
        if self._on_submitted is not None:
            try:
                self._on_submitted(job)
            except Exception as e:
                logger.error(f"Submit hook failed for job {job['job_id']}: {e}")
        self._wake[job_class.queue].set()
        return job["job_id"]

    def wait(
        self, job_id: str, timeout: Optional[float] = None
    ) -> Optional[JobOutcome]:
        """Waits until a job ends.

        Args:
            job_id: Id of the job.
            timeout: Seconds to wait; None for no limit.

        Returns:
            How the job ended, with its result as stored; None on timeout.

        Raises:
            FedbiomedTaskQueueError: unknown job.
        """
        deadline = None if timeout is None else time.monotonic() + timeout
        event = threading.Event()
        with self._lock:
            self._waiters.setdefault(job_id, []).append(event)
        try:
            while True:
                job = self._store.get(job_id)
                if job is None:
                    raise FedbiomedTaskQueueError(
                        f"{ErrorNumbers.FB603.value}: Unknown job {job_id!r}"
                    )
                status = JobStatus(job["status"])
                if status in JobStatus.terminal():
                    return JobOutcome(
                        job_id,
                        status,
                        self._store.load_result(job_id),
                        job.get("error"),
                    )
                # Polls too: a job may end in another process, or its worker die
                remaining = self._poll_interval
                if deadline is not None:
                    remaining = min(remaining, deadline - time.monotonic())
                    if remaining <= 0:
                        return None
                event.wait(remaining)
        finally:
            with self._lock:
                events = self._waiters.get(job_id, [])
                events.remove(event)
                if not events:
                    self._waiters.pop(job_id, None)

    def cancel(
        self,
        job_id: Optional[str] = None,
        *,
        request_id: Optional[str] = None,
        owner_id: Optional[str] = None,
        source: str,
        reason: Optional[str] = None,
    ) -> Optional[dict]:
        """Cancels an active job: a queued one at once, a running one at its next checkpoint.

        Args:
            job_id: Id of the job; else `request_id` finds it.
            request_id: Id of the request the job answers.
            owner_id: If given, only a job of this owner is cancelled.
            source: Who asks.
            reason: Why.

        Returns:
            The job's row, or None if no active job matches.
        """
        job = self._store.request_cancel(
            job_id,
            request_id=request_id,
            owner_id=owner_id,
            source=source,
            reason=reason,
        )
        if job is None:
            return None
        self._publish(
            JobTopic.CANCEL_REQUESTED,
            {"source": source, "reason": reason},
            job,
        )
        self._apply_cancel(job)
        return job

    def recover(self) -> List[dict]:
        """Ends the jobs a stopped process left active; call it before submitting."""
        jobs = self._store.recover()
        for job in jobs:
            publish_status(
                self._publish, job, JobStatus(job["status"]), job.get("error")
            )
        return jobs

    def serve(self) -> None:
        """Starts the workers and the loop, then blocks until `shutdown`.

        The caller holds no lock of the manager: its signal handlers may call `shutdown`.
        """
        self.start().join()

    def start(self) -> threading.Thread:
        """Starts the workers and the loop in background threads.

        Returns:
            The thread of the loop, which ends at `shutdown`.
        """
        self._ensure_workers()
        loop = threading.Thread(target=self._loop, name="fbm-job-loop", daemon=True)
        loop.start()
        return loop

    def shutdown(self, reason: str) -> None:
        """Stops the workers and ends the running jobs `INTERRUPTED`.

        Queued jobs stay queued, for the next `recover()`.
        """
        with self._lock:
            self._stopped.set()
            self._stop_reason = reason
            tokens = dict(self._tokens)
        for wake in self._wake.values():
            wake.set()
        for job, token in tokens.values():
            self._interrupt(job, token)

    def _raise_if_stopped(self) -> None:
        if self._stopped.is_set():
            raise FedbiomedTaskQueueError(
                f"{ErrorNumbers.FB603.value}: Job manager is shut down"
            )

    @staticmethod
    def _worker_id(name: str) -> str:
        return f"{os.getpid()}:{name}"

    def _create(self, job_class: Type[Job], payload: Any, **fields) -> dict:
        """Records a queued job of `job_class` and publishes its status."""
        meta = job_class.describe(job_class.decode(payload))
        job = self._store.create(
            job_class.kind,
            payload,
            queue=job_class.queue,
            meta=meta,
            **fields,
        )
        publish_status(self._publish, job, JobStatus.QUEUED)
        return job

    def _execute(self, job: dict) -> JobOutcome:
        """Runs a `RUNNING` job with a cancel token registered for it."""
        job_id = job["job_id"]
        token = CancelToken(job_id)
        with self._lock:
            self._tokens[job_id] = (job, token)
            stopped = self._stopped.is_set()
        try:
            if stopped:
                self._interrupt(job, token)
                return JobOutcome(job_id, JobStatus.INTERRUPTED, recorded=False)
            return self._runner.execute(job, token)
        finally:
            with self._lock:
                self._tokens.pop(job_id, None)
            self._notify(job_id)

    def _interrupt(self, job: dict, token: CancelToken) -> None:
        """Ends a running job `INTERRUPTED` at shutdown."""
        job_id = job["job_id"]
        token.cancel("shutdown", self._stop_reason)
        if self._store.finish(job_id, JobStatus.INTERRUPTED, error=self._stop_reason):
            publish_status(self._publish, job, JobStatus.INTERRUPTED, self._stop_reason)
        self._notify(job_id)

    def _apply_cancel(self, job: dict) -> None:
        """Applies the cancel flag of `job`; safe to repeat."""
        job_id = job["job_id"]
        source, reason = job.get("cancel_source"), job.get("cancel_reason")
        if job["status"] == JobStatus.QUEUED.value:
            error = cancel_message(job_id, source, reason)
            if self._store.finish(job_id, JobStatus.CANCELLED, error=error):
                publish_status(self._publish, job, JobStatus.CANCELLED, error)
                self._notify(job_id)
                self._done(job, JobOutcome(job_id, JobStatus.CANCELLED, error=error))
            return
        with self._lock:
            running = self._tokens.get(job_id)
        if running is not None:
            running[1].cancel(source, reason)

    def _notify(self, job_id: str) -> None:
        """Wakes the `wait` calls of a job that ended."""
        with self._lock:
            for event in self._waiters.get(job_id, []):
                event.set()

    def _done(self, job: dict, outcome: JobOutcome) -> None:
        if self._on_done is None:
            return
        # The job's events reach the subscribers before its reply
        if self._events is not None and not self._events.flush(job["job_id"]):
            logger.warning(
                f"Events of job {job['job_id']} not flushed before its reply"
            )
        try:
            self._on_done(job, outcome)
        except Exception as e:
            logger.error(f"Done hook failed for job {job['job_id']}: {e}")

    def _ensure_workers(self) -> None:
        """Starts the missing worker threads, restarting dead ones."""
        if self._stopped.is_set():
            return
        for queue, count in self._slots.items():
            for i in range(count):
                name = f"fbm-job-{queue}" if count == 1 else f"fbm-job-{queue}-{i}"
                thread = self._workers.get(name)
                if thread is not None and thread.is_alive():
                    continue
                if thread is not None:
                    logger.warning(f"Job worker {name} died, restarting it")
                thread = threading.Thread(
                    target=self._work, args=(queue, name), name=name, daemon=True
                )
                self._workers[name] = thread
                thread.start()

    def _work(self, queue: str, name: str) -> None:
        """Worker: runs the queued jobs of `queue`, oldest first."""
        worker_id = self._worker_id(name)
        wake = self._wake[queue]
        while not self._stopped.is_set():
            # Cleared before claiming, so a submit during the claim is not missed
            wake.clear()
            try:
                job = self._store.claim(worker_id, [queue])
                if job is None:
                    wake.wait(self._poll_interval)
                    continue
                publish_status(self._publish, job, JobStatus.RUNNING)
                outcome = self._execute(job)
                if outcome.recorded:
                    self._done(job, outcome)
            except Exception as e:
                logger.error(f"Job worker {name}: {e}")
                self._stopped.wait(self._poll_interval)

    def _loop(self) -> None:
        """Applies cancels from other processes and keeps the workers alive."""
        while not self._stopped.wait(self._poll_interval):
            try:
                for job in self._store.pending_cancels():
                    self._apply_cancel(job)
                self._ensure_workers()
            except Exception as e:
                logger.error(f"Job manager loop: {e}")
