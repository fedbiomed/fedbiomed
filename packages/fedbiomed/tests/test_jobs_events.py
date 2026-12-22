import threading
import time

import pytest

from fedbiomed.common.exceptions import FedbiomedTaskQueueError
from fedbiomed.common.jobs import EventBus, JobStatus, JobStore, JobTopic

TIMEOUT = 5


class Gate:
    """Subscriber that holds the dispatcher until released."""

    def __init__(self):
        self.entered = threading.Event()
        self.release = threading.Event()

    def __call__(self, event):
        self.entered.set()
        self.release.wait(TIMEOUT)


@pytest.fixture
def store(node_db_path, tmp_path):
    return JobStore(node_db_path, str(tmp_path / "var" / "jobs"))


@pytest.fixture
def make_bus(store):
    buses = []

    def make(**kwargs):
        bus = EventBus(store, **kwargs)
        buses.append(bus)
        return bus

    yield make
    for bus in buses:
        bus.close()


@pytest.fixture
def job(store):
    return store.create(
        "echo",
        {},
        status=JobStatus.RUNNING,
        request_id="req_1",
        owner_id="researcher_1",
        experiment_id="exp_1",
    )


def _hold(bus):
    """Blocks the dispatcher; returns the gate to release it."""
    gate = Gate()
    bus.subscribe(gate, topic="gate")
    bus.publish("gate")
    assert gate.entered.wait(TIMEOUT)
    return gate


def _topics(store, job_id):
    return [e["topic"] for e in store.events(job_id)]


def test_publish_saves_and_dispatches_enriched_event(make_bus, store, job):
    bus = make_bus()
    received = []
    bus.subscribe(received.append)

    bus.publish(JobTopic.STATUS, {"status": "RUNNING"}, job)

    assert bus.flush(job["job_id"])
    [event] = received
    [saved] = store.events(job["job_id"])
    assert event["event_id"] == saved["event_id"]
    assert event["topic"] == JobTopic.STATUS
    assert event["data"] == {"status": "RUNNING"}
    assert event["created_at"] == saved["created_at"]
    assert (event["job_id"], event["kind"], event["request_id"]) == (
        job["job_id"],
        "echo",
        "req_1",
    )
    assert (event["owner_id"], event["experiment_id"]) == ("researcher_1", "exp_1")


def test_global_event_has_no_job_ids(make_bus, store):
    bus = make_bus()
    received = []
    bus.subscribe(received.append)

    bus.publish(JobTopic.N2N_REQUEST_UNSERVED, {"node": "n1"})

    bus.close()
    assert received[0]["job_id"] is None
    assert received[0]["kind"] is None
    assert _topics(store, None) == [JobTopic.N2N_REQUEST_UNSERVED]


def test_default_persist_skips_logs(make_bus, store, job):
    bus = make_bus()
    received = []
    bus.subscribe(received.append)

    bus.publish(JobTopic.LOG_SCALAR, {"loss": 1.0}, job)
    bus.publish(JobTopic.STATUS, {"status": "RUNNING"}, job)

    assert bus.flush(job["job_id"])
    assert _topics(store, job["job_id"]) == [JobTopic.STATUS]
    assert received[0]["topic"] == JobTopic.LOG_SCALAR
    assert received[0]["event_id"] is None


def test_custom_persist_is_honoured(make_bus, store, job):
    bus = make_bus(persist=lambda topic: topic == JobTopic.LOG_SCALAR)

    bus.publish(JobTopic.LOG_SCALAR, {"loss": 1.0}, job)
    bus.publish(JobTopic.STATUS, {"status": "RUNNING"}, job)

    assert bus.flush(job["job_id"])
    assert _topics(store, job["job_id"]) == [JobTopic.LOG_SCALAR]


def test_subscribe_by_topic_prefix_and_job(make_bus, store, job):
    other = store.create("echo", {}, status=JobStatus.RUNNING)
    bus = make_bus()
    logs, of_job = [], []
    bus.subscribe(logs.append, topic=JobTopic.LOG)
    bus.subscribe(of_job.append, job_id=job["job_id"])

    bus.publish(JobTopic.LOG_SCALAR, {}, job)
    bus.publish("job.logx", {}, job)
    bus.publish(JobTopic.STATUS, {}, other)

    assert bus.flush(job["job_id"]) and bus.flush(other["job_id"])
    assert [e["topic"] for e in logs] == [JobTopic.LOG_SCALAR]
    assert [e["topic"] for e in of_job] == [JobTopic.LOG_SCALAR, "job.logx"]


def test_unsubscribe(make_bus, job):
    bus = make_bus()
    received = []
    unsubscribe = bus.subscribe(received.append)

    bus.publish(JobTopic.STATUS, {}, job)
    assert bus.flush(job["job_id"])
    unsubscribe()
    bus.publish(JobTopic.STATUS, {}, job)
    assert bus.flush(job["job_id"])

    assert len(received) == 1


def test_failing_subscriber_does_not_stop_others(make_bus, store, job):
    bus = make_bus()
    received = []

    def fail(event):
        raise RuntimeError("subscriber down")

    bus.subscribe(fail)
    bus.subscribe(received.append)

    bus.publish(JobTopic.STATUS, {}, job)

    assert bus.flush(job["job_id"])
    assert len(received) == 1
    assert _topics(store, job["job_id"]) == [JobTopic.STATUS]


def test_progress_is_coalesced_per_batch(make_bus, store, job):
    bus = make_bus()
    received = []
    bus.subscribe(received.append, topic=JobTopic.PROGRESS)
    gate = _hold(bus)

    for step in (1, 2, 3):
        bus.publish(JobTopic.PROGRESS, {"step": step}, job)
    gate.release.set()

    assert bus.flush(job["job_id"])
    assert [e["data"] for e in received] == [{"step": 3}]
    assert [e["data"] for e in store.events(job["job_id"])] == [{"step": 3}]
    assert store.get(job["job_id"])["progress"] == {"step": 3}


def test_progress_is_kept_after_job_ended(make_bus, store, job):
    bus = make_bus()
    store.finish(job["job_id"], JobStatus.SUCCEEDED)

    bus.publish(JobTopic.PROGRESS, {"step": 9}, job)

    assert bus.flush(job["job_id"])
    assert store.get(job["job_id"])["progress"] == {"step": 9}


def test_overload_drops_oldest_droppable_only(make_bus, store, job):
    bus = make_bus(max_pending=2)
    received = []
    bus.subscribe(received.append, topic=JobTopic.LOG)
    gate = _hold(bus)

    for name in ("a", "b", "c"):
        bus.publish(JobTopic.LOG_SCALAR, {"name": name}, job)
    for status in ("x", "y", "z"):
        bus.publish(JobTopic.STATUS, {"status": status}, job)
    gate.release.set()

    assert bus.flush(job["job_id"])
    assert [e["data"]["name"] for e in received] == ["b", "c"]
    assert [e["data"]["status"] for e in store.events(job["job_id"])] == [
        "x",
        "y",
        "z",
    ]


def test_flush_waits_for_slow_subscriber(make_bus, job):
    bus = make_bus()
    received = []

    def slow(event):
        time.sleep(0.2)
        received.append(event)

    bus.subscribe(slow)
    bus.publish(JobTopic.STATUS, {}, job)

    assert bus.flush(job["job_id"])
    assert len(received) == 1


def test_flush_times_out(make_bus, job):
    bus = make_bus()
    gate = _hold(bus)
    bus.publish(JobTopic.STATUS, {}, job)

    assert not bus.flush(job["job_id"], timeout=0.1)
    gate.release.set()
    assert bus.flush(job["job_id"])


def test_flush_from_subscriber_returns_at_once(make_bus, job):
    bus = make_bus()
    results = []
    bus.subscribe(lambda event: results.append(bus.flush(event["job_id"])))

    bus.publish(JobTopic.STATUS, {}, job)

    assert bus.flush(job["job_id"])
    assert results == [False]


def test_flush_of_job_without_events(make_bus):
    assert make_bus().flush("job_none", timeout=0)


def test_publish_after_close_saves_at_once(make_bus, store, job):
    bus = make_bus()
    received = []
    bus.subscribe(received.append)
    bus.close()
    bus.close()

    bus.publish(JobTopic.STATUS, {"status": "INTERRUPTED"}, job)
    bus.publish(JobTopic.LOG_SCALAR, {}, job)

    assert _topics(store, job["job_id"]) == [JobTopic.STATUS]
    assert received == []


def test_close_dispatches_queued_events(make_bus, store, job):
    bus = make_bus()
    received = []
    bus.subscribe(received.append)
    gate = _hold(bus)
    bus.publish(JobTopic.STATUS, {}, job)

    threading.Timer(0.1, gate.release.set).start()
    bus.close()

    assert len(received) == 1
    assert _topics(store, job["job_id"]) == [JobTopic.STATUS]


def test_replay(make_bus, job):
    bus = make_bus()
    for status in ("QUEUED", "RUNNING", "SUCCEEDED"):
        bus.publish(JobTopic.STATUS, {"status": status}, job)
    assert bus.flush(job["job_id"])

    first, *rest = bus.replay(job["job_id"])

    assert first["data"] == {"status": "QUEUED"}
    assert bus.replay(job["job_id"], after_id=first["event_id"]) == rest
    assert [e["data"]["status"] for e in rest] == ["RUNNING", "SUCCEEDED"]


def test_event_of_unknown_job_does_not_lose_batch(make_bus, store, job):
    bus = make_bus()
    received = []
    bus.subscribe(received.append)
    gate = _hold(bus)

    bus.publish(JobTopic.STATUS, {}, {"job_id": "job_unknown"})
    bus.publish(JobTopic.STATUS, {}, job)
    gate.release.set()

    assert bus.flush(job["job_id"]) and bus.flush("job_unknown")
    assert _topics(store, job["job_id"]) == [JobTopic.STATUS]
    assert [e["event_id"] is None for e in received] == [True, False]


@pytest.mark.parametrize("sizes", [{"max_pending": 0}, {"batch_size": 0}])
def test_invalid_sizes_are_refused(store, sizes):
    with pytest.raises(FedbiomedTaskQueueError, match="FB603"):
        EventBus(store, **sizes)
