# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

"""Event bus of the jobs: non-blocking publish, persistence and subscribers by topic."""

import threading
from collections import deque
from dataclasses import dataclass
from typing import Callable, Deque, Dict, List, Optional, Tuple

from fedbiomed.common.constants import ErrorNumbers
from fedbiomed.common.db import utc_iso
from fedbiomed.common.exceptions import FedbiomedTaskQueueError
from fedbiomed.common.jobs._entry import JobStatus
from fedbiomed.common.jobs._store import JobStore
from fedbiomed.common.jobs._topics import JobTopic
from fedbiomed.common.logger import logger

Subscriber = Callable[[dict], None]

# Columns of `JobEvents` an event fills
_COLUMNS = ("topic", "job_id", "data", "created_at")
# Ids copied from the job's row into each of its events
_JOB_FIELDS = ("job_id", "kind", "owner_id", "experiment_id", "request_id")


def matches(topic: str, prefix: str) -> bool:
    """Tells whether `topic` is `prefix` or one of its subtopics."""
    return topic == prefix or topic.startswith(prefix + ".")


def default_persist(topic: str) -> bool:
    """Persists every topic but job logs, which subscribers forward."""
    return not matches(topic, JobTopic.LOG)


def is_droppable(topic: str) -> bool:
    """Tells whether events of `topic` may be dropped under overload."""
    return topic == JobTopic.PROGRESS or matches(topic, JobTopic.LOG)


def make_event(topic: str, data: Optional[dict], job: Optional[dict]) -> dict:
    """Builds an event, with the ids of `job` (None for a global event)."""
    job = job or {}
    event = {"event_id": None, "topic": topic, "data": data, "created_at": utc_iso()}
    event.update({k: job.get(k) for k in _JOB_FIELDS})
    return event


def save_events(store: JobStore, events: List[dict]) -> List[Optional[int]]:
    """Saves events in `JobEvents`, and each job's latest progress in `Jobs.progress`.

    An event that cannot be saved (e.g. its job was purged) is logged and skipped.

    Args:
        store: Store of the jobs.
        events: Events built by `make_event`.

    Returns:
        The `event_id` of each event, in order; None for an event not saved.
    """
    rows = [{k: e.get(k) for k in _COLUMNS} for e in events]
    try:
        ids: List[Optional[int]] = list(store.add_events(rows))
    except Exception:
        # One bad event must not lose the batch
        ids = []
        for row in rows:
            try:
                ids.extend(store.add_events([row]))
            except Exception as e:
                ids.append(None)
                logger.error(
                    f"Job event {row['topic']} of {row['job_id']} not recorded: {e}"
                )

    progress = {
        e["job_id"]: e["data"]
        for e in events
        if e["topic"] == JobTopic.PROGRESS and e.get("job_id") is not None
    }
    for job_id, data in progress.items():
        try:
            # Also after the job ended: its last progress may arrive late
            store.update(job_id, set(JobStatus), progress=data)
        except Exception as e:
            logger.error(f"Progress of job {job_id} not recorded: {e}")
    return ids


def _coalesce(batch: List[dict]) -> List[dict]:
    """Keeps only the latest progress event of each job."""
    latest = {
        e["job_id"]: i
        for i, e in enumerate(batch)
        if e["topic"] == JobTopic.PROGRESS and e["job_id"] is not None
    }
    return [
        e
        for i, e in enumerate(batch)
        if e["topic"] != JobTopic.PROGRESS
        or e["job_id"] is None
        or latest[e["job_id"]] == i
    ]


@dataclass(frozen=True)
class _Subscription:
    callback: Subscriber
    topic: str
    job_id: Optional[str]

    def wants(self, event: dict) -> bool:
        return matches(event["topic"], self.topic) and (
            self.job_id is None or self.job_id == event["job_id"]
        )


class EventBus:
    """Publishes job events without blocking, then persists and dispatches them.

    A dispatcher thread takes the published events in order, saves the topics
    `persist` accepts, then calls the matching subscribers. Under overload the
    oldest progress and log events are dropped; other topics never are.
    Its creator closes it.
    """

    def __init__(
        self,
        store: JobStore,
        *,
        persist: Optional[Callable[[str], bool]] = None,
        max_pending: int = 10_000,
        batch_size: int = 500,
    ) -> None:
        """Initialize, and start the dispatcher thread.

        Args:
            store: Store where events are saved.
            persist: Tells whether a topic is saved; `default_persist` if None.
            max_pending: Droppable events queued at most before dropping the oldest.
            batch_size: Events handled at most per dispatcher iteration.

        Raises:
            FedbiomedTaskQueueError: `max_pending` or `batch_size` is not positive.
        """
        if max_pending < 1 or batch_size < 1:
            raise FedbiomedTaskQueueError(
                f"{ErrorNumbers.FB603.value}: Invalid event bus sizes "
                f"max_pending={max_pending}, batch_size={batch_size}"
            )
        self._store = store
        self._persist = persist or default_persist
        self._max_pending = max_pending
        self._batch_size = batch_size

        self._cond = threading.Condition()
        self._queue: Deque[dict] = deque()
        self._droppable = 0
        # Events queued or being dispatched, by job id
        self._pending: Dict[str, int] = {}
        # Replaced, never changed in place: read without the lock
        self._subscriptions: Tuple[_Subscription, ...] = ()
        self._closed = False

        self._thread = threading.Thread(
            target=self._dispatch, name="fbm-job-events", daemon=True
        )
        self._thread.start()

    def publish(
        self, topic: str, data: Optional[dict] = None, job: Optional[dict] = None
    ) -> None:
        """Queues an event; never waits for persistence or subscribers.

        Once the bus is closed, the event is saved at once if persisted, and
        not dispatched.

        Args:
            topic: Topic of the event.
            data: Content of the event.
            job: Row of the job it belongs to; None for a global event.
        """
        event = make_event(topic, data, job)
        with self._cond:
            if not self._closed:
                if is_droppable(topic):
                    if self._droppable >= self._max_pending:
                        self._drop_oldest()
                    self._droppable += 1
                self._queue.append(event)
                self._count(event["job_id"], 1)
                self._cond.notify_all()
                return
        if self._persist(topic):
            save_events(self._store, [event])

    def subscribe(
        self,
        callback: Subscriber,
        *,
        topic: str = "job",
        job_id: Optional[str] = None,
    ) -> Callable[[], None]:
        """Calls `callback(event)` on the dispatcher thread for matching events.

        Args:
            callback: Receives a copy of each event; must not block for long.
            topic: Topic prefix: `job.log` matches `job.log.scalar`.
            job_id: Only events of this job, if given.

        Returns:
            A function that removes the subscription.
        """
        subscription = _Subscription(callback, topic, job_id)
        with self._cond:
            self._subscriptions = self._subscriptions + (subscription,)

        def unsubscribe() -> None:
            with self._cond:
                self._subscriptions = tuple(
                    s for s in self._subscriptions if s is not subscription
                )

        return unsubscribe

    def flush(self, job_id: str, timeout: float = 5.0) -> bool:
        """Waits until every event published for `job_id` reached the subscribers.

        Args:
            job_id: Id of the job.
            timeout: Seconds to wait at most.

        Returns:
            True if flushed; False on timeout, or when called from a subscriber,
                which cannot wait for its own dispatcher.
        """
        if threading.current_thread() is self._thread:
            return False
        with self._cond:
            return self._cond.wait_for(lambda: job_id not in self._pending, timeout)

    def replay(
        self, job_id: Optional[str], after_id: Optional[int] = None
    ) -> List[dict]:
        """Returns the saved events of `job_id` (global ones if None), oldest first.

        Args:
            job_id: Id of the job, or None for global events.
            after_id: Only events after this `event_id`.
        """
        return self._store.events(job_id, after_id)

    def close(self, timeout: float = 5.0) -> None:
        """Dispatches the queued events, then stops the thread; safe to repeat.

        Args:
            timeout: Seconds to wait at most for the queue to drain.
        """
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        if threading.current_thread() is not self._thread:
            self._thread.join(timeout)

    # Internals, called with the lock held unless stated

    def _count(self, job_id: Optional[str], delta: int) -> None:
        """Updates the number of pending events of a job."""
        if job_id is None:
            return
        count = self._pending.get(job_id, 0) + delta
        if count > 0:
            self._pending[job_id] = count
        else:
            self._pending.pop(job_id, None)

    def _drop_oldest(self) -> None:
        """Removes the oldest droppable event from the queue."""
        for i, event in enumerate(self._queue):
            if is_droppable(event["topic"]):
                del self._queue[i]
                self._droppable -= 1
                self._count(event["job_id"], -1)
                return

    def _dispatch(self) -> None:
        """Dispatcher thread: handles the queue in batches until closed and drained."""
        while True:
            with self._cond:
                while not self._queue and not self._closed:
                    self._cond.wait()
                if not self._queue:
                    return
                n = min(len(self._queue), self._batch_size)
                batch = [self._queue.popleft() for _ in range(n)]
                self._droppable -= sum(is_droppable(e["topic"]) for e in batch)
            try:
                self._handle(batch)
            except Exception as e:
                logger.error(f"Job event bus: {e}")
            finally:
                with self._cond:
                    for event in batch:
                        self._count(event["job_id"], -1)
                    self._cond.notify_all()

    def _handle(self, batch: List[dict]) -> None:
        """Saves then dispatches a batch; runs without the lock."""
        events = _coalesce(batch)
        saved = [e for e in events if self._persist(e["topic"])]
        if saved:
            for event, event_id in zip(
                saved, save_events(self._store, saved), strict=True
            ):
                event["event_id"] = event_id
        for event in events:
            for subscription in self._subscriptions:
                if not subscription.wants(event):
                    continue
                try:
                    subscription.callback(dict(event))
                except Exception as e:
                    logger.error(
                        f"Job event subscriber failed on {event['topic']} "
                        f"of {event['job_id']}: {e}"
                    )
