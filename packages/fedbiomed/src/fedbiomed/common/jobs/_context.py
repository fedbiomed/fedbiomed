# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

"""What a running job sees: its context and its cancel token."""

import threading
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Callable, Iterator, Optional

from fedbiomed.common.constants import ErrorNumbers
from fedbiomed.common.exceptions import FedbiomedJobCancelledError

from ._topics import JobTopic

# (topic, data, job)
Publisher = Callable[[str, Optional[dict], Optional[dict]], None]


def cancel_message(job_id: str, source: Optional[str], reason: Optional[str]) -> str:
    """Text describing the cancel of a job."""
    return f"Job {job_id} cancelled by {source}: {reason}"


class CancelToken:
    """Cancellation flag of a job, checked by the job at its checkpoints."""

    def __init__(self, job_id: Optional[str]) -> None:
        self._job_id = job_id
        self._event = threading.Event()
        self._lock = threading.Lock()
        self._source: Optional[str] = None
        self._reason: Optional[str] = None

    def cancel(self, source: str, reason: Optional[str] = None) -> None:
        """Sets the flag; the first call is kept."""
        with self._lock:
            if self._event.is_set():
                return
            self._source, self._reason = source, reason
            self._event.set()

    def is_cancelled(self) -> bool:
        return self._event.is_set()

    def source(self) -> Optional[str]:
        return self._source

    def reason(self) -> Optional[str]:
        return self._reason

    def message(self) -> str:
        """Text describing the cancel."""
        return cancel_message(self._job_id, self._source, self._reason)

    def raise_if_cancelled(self) -> None:
        """Raises `FedbiomedJobCancelledError` if the flag is set."""
        if self._event.is_set():
            raise FedbiomedJobCancelledError(
                f"{ErrorNumbers.FB603.value}: {self.message()}"
            )


@dataclass
class JobContext:
    """What a running job receives."""

    job: dict
    workspace: str
    workdir: str
    cancel_token: CancelToken
    _publish: Publisher = field(repr=False)

    def publish(self, topic: str, data: Optional[dict] = None) -> None:
        """Publishes an event of this job."""
        self._publish(topic, data, self.job)

    def report_progress(self, **values) -> None:
        """Publishes the job's progress."""
        self._publish(JobTopic.PROGRESS, values, self.job)


_CURRENT: ContextVar[Optional[JobContext]] = ContextVar(
    "fedbiomed_current_job", default=None
)


@contextmanager
def job_running(ctx: JobContext) -> Iterator[JobContext]:
    """Makes `ctx` the current job of this thread while inside the block."""
    token = _CURRENT.set(ctx)
    try:
        yield ctx
    finally:
        _CURRENT.reset(token)


def current_job() -> Optional[JobContext]:
    """Returns the context of the job running in this thread, else None."""
    return _CURRENT.get()


def raise_if_cancelled() -> None:
    """Checkpoint: raises if the current job is cancelled; no-op outside a job."""
    ctx = _CURRENT.get()
    if ctx is not None:
        ctx.cancel_token.raise_if_cancelled()
