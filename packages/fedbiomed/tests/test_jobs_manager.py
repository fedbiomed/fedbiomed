import os
import threading
import time
from contextlib import contextmanager

import pytest
from fedbiomed.common.exceptions import (
    FedbiomedJobCancelledError,
    FedbiomedTaskQueueError,
)
from fedbiomed.common.jobs import (
    CancelToken,
    EventBus,
    Job,
    JobManager,
    JobRouter,
    JobRunner,
    JobStatus,
    JobStore,
    JobTopic,
    current_job,
    raise_if_cancelled,
)

TIMEOUT = 5


def _wait_for(predicate, timeout=TIMEOUT):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    raise AssertionError("condition not met in time")


# Jobs


class Echo(Job):
    kind = "echo"

    @classmethod
    def describe(cls, request):
        return {"keys": sorted(request)}

    def run(self):
        return {"echo": self._request, "current": current_job() is self._ctx}


class LongEcho(Echo):
    kind = "long_echo"
    queue = "long"


class Ping(Job):
    kind = "ping"
    queue = "immediate"

    def run(self):
        return "pong"


class Fail(Job):
    kind = "fail"

    def run(self):
        raise ValueError("boom")


class ErrorResult(Job):
    kind = "error_result"

    def run(self):
        return {"ok": False}

    def error_of(self, result):
        return None if result["ok"] else "not ok"


class SwallowCancel(Job):
    kind = "swallow"

    def run(self):
        try:
            raise_if_cancelled()
        except FedbiomedJobCancelledError:
            return "swallowed"


class Interrupt(Job):
    kind = "interrupt"

    def run(self):
        raise KeyboardInterrupt


class Exit(Job):
    kind = "exit"

    def run(self):
        raise SystemExit


class Progress(Job):
    kind = "progress"

    def run(self):
        self._ctx.report_progress(step=1)
        self._ctx.publish("job.custom", {"a": 1})
        with open(os.path.join(self._ctx.workdir, "scratch"), "w") as f:
            f.write("x")
        return self._ctx.workdir


class JobLog(Job):
    kind = "job_log"

    def run(self):
        self._ctx.publish(JobTopic.LOG_SCALAR, {"loss": 0.5})
        return "done"


class Control:
    """Lets a test drive a `Blocking` job, given to it as deps."""

    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()
        self.ended = threading.Event()


class Blocking(Job):
    """Runs until released, with a checkpoint at each step."""

    kind = "blocking"
    queue = "long"

    def run(self):
        control = self._deps
        control.started.set()
        try:
            while not control.release.is_set():
                raise_if_cancelled()
                time.sleep(0.01)
            return "released"
        finally:
            control.ended.set()


class Counter(Job):
    """Counts its runs on `self`: a shared object would count across jobs."""

    kind = "counter"

    def run(self):
        self.runs = getattr(self, "runs", 0) + 1
        return self.runs


class Explicit(Job):
    """Built by its own `create` from only what it needs."""

    kind = "explicit"

    def __init__(self, job_id, request, prefix):
        self._job_id = job_id
        self._request = request
        self._prefix = prefix

    @classmethod
    def create(cls, ctx, request, deps):
        deps["seen"].append("create")
        return cls(ctx.job["job_id"], request, deps["prefix"])

    def run(self):
        return [self._job_id, self._prefix + self._request]


class BadCreate(Job):
    kind = "bad_create"

    @classmethod
    def create(cls, ctx, request, deps):
        raise ValueError("cannot build")

    def run(self):
        return "never"


# Fixtures


@pytest.fixture
def store(node_db_path, tmp_path):
    return JobStore(node_db_path, str(tmp_path / "var" / "jobs"))


@pytest.fixture
def blocking():
    control = Control()
    yield control
    control.release.set()


@pytest.fixture
def router(blocking):
    router = JobRouter()
    for job_class in (
        Echo,
        LongEcho,
        Ping,
        Fail,
        ErrorResult,
        SwallowCancel,
        Interrupt,
        Exit,
        Progress,
        JobLog,
        Counter,
        BadCreate,
    ):
        router.add(job_class)
    router.add(Blocking, blocking)
    return router


class Hooks:
    def __init__(self):
        self.submitted = []
        self.done = {}

    def on_submitted(self, job):
        self.submitted.append(job)

    def on_done(self, job, outcome):
        self.done[job["job_id"]] = outcome

    def wait_done(self, job_id):
        _wait_for(lambda: job_id in self.done)
        return self.done[job_id]


@pytest.fixture
def hooks():
    return Hooks()


@pytest.fixture
def make_manager(store, router, hooks):
    managers, buses = [], []

    def make(**kwargs):
        kwargs.setdefault("slots", {"default": 1, "long": 1, "immediate": 1})
        kwargs.setdefault("poll_interval", 0.05)
        manager = JobManager(
            store,
            router,
            on_submitted=hooks.on_submitted,
            on_done=hooks.on_done,
            **kwargs,
        )
        managers.append(manager)
        if kwargs.get("events") is not None:
            buses.append(kwargs["events"])
        return manager

    yield make
    for manager in managers:
        manager.shutdown("test end")
    for bus in buses:
        bus.close()


def _statuses(store, job_id):
    return [
        e["data"]["status"]
        for e in store.events(job_id)
        if e["topic"] == JobTopic.STATUS
    ]


def _running(store, kind="echo", payload=None):
    return store.create(kind, payload or {}, status=JobStatus.RUNNING)


# Router


def test_router_add_get_has():
    router = JobRouter()
    router.add(Echo)

    assert router.has("echo")
    assert not router.has("nope")
    assert router.get("echo") is Echo


def test_router_refuses_duplicate_and_unknown_kinds():
    router = JobRouter()
    router.add(Echo)

    with pytest.raises(FedbiomedTaskQueueError, match="FB603"):
        router.add(Echo)
    with pytest.raises(FedbiomedTaskQueueError, match="FB603"):
        router.get("nope")
    with pytest.raises(FedbiomedTaskQueueError, match="FB603"):
        router.build("nope", None, {})


def test_router_builds_a_new_job_with_its_deps():
    router = JobRouter()
    deps = object()
    router.add(Echo, deps)

    first = router.build("echo", "ctx", {"x": 1})
    second = router.build("echo", "ctx", {"x": 1})

    assert isinstance(first, Echo)
    assert first is not second
    assert (first._ctx, first._request, first._deps) == ("ctx", {"x": 1}, deps)


# Context


def test_checkpoint_outside_a_job_is_noop():
    assert current_job() is None
    raise_if_cancelled()


def test_cancel_token_keeps_first_cancel():
    token = CancelToken("job_1")
    token.raise_if_cancelled()

    token.cancel("researcher", "first")
    token.cancel("node_cli", "second")

    assert token.is_cancelled()
    assert token.source() == "researcher"
    with pytest.raises(
        FedbiomedJobCancelledError, match="job_1 cancelled by researcher: first"
    ):
        token.raise_if_cancelled()


# Runner


def test_runner_success_saves_result_progress_and_events(store, router):
    job = _running(store, "progress")

    outcome = JobRunner(store, router).execute(job, CancelToken(job["job_id"]))

    assert outcome.status == JobStatus.SUCCEEDED
    assert outcome.recorded
    row = store.get(job["job_id"])
    assert row["status"] == "SUCCEEDED"
    assert row["progress"] == {"step": 1}
    assert store.load_result(job["job_id"]) == outcome.result
    assert not os.path.exists(outcome.result)  # work/ removed
    assert not os.path.exists(job["payload_path"])
    assert [e["topic"] for e in store.events(job["job_id"])] == [
        JobTopic.PROGRESS,
        "job.custom",
        JobTopic.STATUS,
    ]
    assert current_job() is None


def test_runner_sets_current_job(store, router):
    job = _running(store, "echo", {"x": 1})

    outcome = JobRunner(store, router).execute(job, CancelToken(job["job_id"]))

    assert outcome.result == {"echo": {"x": 1}, "current": True}


def test_runner_builds_one_job_per_execution(store, router):
    runner = JobRunner(store, router)
    outcomes = [
        runner.execute(job, CancelToken(job["job_id"]))
        for job in (_running(store, "counter"), _running(store, "counter"))
    ]

    assert [o.result for o in outcomes] == [1, 1]


def test_runner_builds_the_job_by_its_create_inside_wrap(store):
    seen = []

    @contextmanager
    def wrap(job):
        seen.append("enter")
        yield
        seen.append("exit")

    router = JobRouter()
    router.add(Explicit, {"seen": seen, "prefix": "p-"})
    job = _running(store, "explicit", "x")

    outcome = JobRunner(store, router, wrap=wrap).execute(
        job, CancelToken(job["job_id"])
    )

    assert outcome.result == [job["job_id"], "p-x"]
    assert seen == ["enter", "create", "exit"]


def test_runner_create_failure_fails(store, router):
    job = _running(store, "bad_create")

    outcome = JobRunner(store, router).execute(job, CancelToken(job["job_id"]))

    assert outcome.status == JobStatus.FAILED
    assert outcome.error == "cannot build"


def test_runner_exception_fails(store, router):
    job = _running(store, "fail")

    outcome = JobRunner(store, router).execute(job, CancelToken(job["job_id"]))

    assert outcome.status == JobStatus.FAILED
    assert outcome.error == "boom"
    assert store.get(job["job_id"])["error"] == "boom"


def test_runner_error_result_fails_and_keeps_result(store, router):
    job = _running(store, "error_result")

    outcome = JobRunner(store, router).execute(job, CancelToken(job["job_id"]))

    assert outcome.status == JobStatus.FAILED
    assert outcome.error == "not ok"
    assert store.load_result(job["job_id"]) == {"ok": False}


def test_runner_unknown_kind_fails(store, router):
    job = _running(store, "nope")

    outcome = JobRunner(store, router).execute(job, CancelToken(job["job_id"]))

    assert outcome.status == JobStatus.FAILED
    assert "FB603" in outcome.error


def test_runner_cancel_wins_when_swallowed(store, router):
    job = _running(store, "swallow")
    token = CancelToken(job["job_id"])
    token.cancel("node_cli", "stop")

    outcome = JobRunner(store, router).execute(job, token)

    assert outcome.status == JobStatus.CANCELLED
    assert outcome.result is None
    assert outcome.error == f"Job {job['job_id']} cancelled by node_cli: stop"
    assert store.load_result(job["job_id"]) is None


@pytest.mark.parametrize(
    "kind, error", [("exit", "SystemExit()"), ("interrupt", "KeyboardInterrupt()")]
)
def test_runner_base_exception_fails_the_job(store, router, kind, error):
    job = _running(store, kind)

    outcome = JobRunner(store, router).execute(job, CancelToken(job["job_id"]))

    assert (outcome.status, outcome.error) == (JobStatus.FAILED, error)
    assert outcome.recorded
    assert store.get(job["job_id"])["status"] == "FAILED"
    assert current_job() is None


def test_runner_enters_wrap(store, router):
    seen = []

    @contextmanager
    def wrap(job):
        seen.append(("enter", job["job_id"]))
        yield
        seen.append(("exit", job["job_id"]))

    job = _running(store)
    JobRunner(store, router, wrap=wrap).execute(job, CancelToken(job["job_id"]))

    assert seen == [("enter", job["job_id"]), ("exit", job["job_id"])]


def test_runner_late_finish_is_not_recorded(store, router):
    job = _running(store)
    store.finish(job["job_id"], JobStatus.INTERRUPTED)

    outcome = JobRunner(store, router).execute(job, CancelToken(job["job_id"]))

    assert not outcome.recorded
    assert store.get(job["job_id"])["status"] == "INTERRUPTED"


# Manager


def test_submit_runs_job_and_calls_hooks(make_manager, store, hooks):
    manager = make_manager()
    manager.start()

    job_id = manager.submit("echo", {"x": 1}, request_id="req_1", owner_id="r1")
    outcome = hooks.wait_done(job_id)

    assert outcome.status == JobStatus.SUCCEEDED
    assert outcome.result == {"echo": {"x": 1}, "current": True}
    assert [j["job_id"] for j in hooks.submitted] == [job_id]
    row = store.get(job_id)
    assert row["meta"] == {"keys": ["x"]}
    assert row["worker_id"].endswith(":fbm-job-default")
    assert _statuses(store, job_id) == ["QUEUED", "RUNNING", "SUCCEEDED"]


def test_accepts_and_submit_refusals(make_manager):
    manager = make_manager(slots={"default": 1})

    assert manager.accepts("echo")
    assert not manager.accepts("nope")
    with pytest.raises(FedbiomedTaskQueueError, match="FB603"):
        manager.submit("nope", {})
    with pytest.raises(FedbiomedTaskQueueError, match="queue 'immediate'"):
        manager.submit("ping", {})


@pytest.mark.parametrize("slots", [{}, {"default": 0}, {"default": "1"}])
def test_invalid_slots_are_refused(store, router, slots):
    with pytest.raises(FedbiomedTaskQueueError, match="FB603"):
        JobManager(store, router, slots=slots)


def test_immediate_lane_runs_while_long_lane_is_busy(make_manager, hooks, blocking):
    manager = make_manager()
    manager.start()

    long_id = manager.submit("blocking", {})
    assert blocking.started.wait(TIMEOUT)
    ping_id = manager.submit("ping", {})

    assert hooks.wait_done(ping_id).result == "pong"
    assert long_id not in hooks.done

    blocking.release.set()
    assert hooks.wait_done(long_id).status == JobStatus.SUCCEEDED


def test_cancel_queued_job(make_manager, store, hooks, blocking):
    manager = make_manager()
    manager.start()
    manager.submit("blocking", {})
    assert blocking.started.wait(TIMEOUT)
    queued_id = manager.submit("long_echo", {})

    job = manager.cancel(queued_id, source="node_gui", reason="no")

    assert job["cancel_source"] == "node_gui"
    outcome = hooks.done[queued_id]
    assert outcome.status == JobStatus.CANCELLED
    assert "cancelled by node_gui: no" in outcome.error
    blocking.release.set()
    _wait_for(lambda: len(hooks.done) == 2)
    assert _statuses(store, queued_id) == ["QUEUED", "CANCELLED"]


def test_cancel_running_job_stops_at_checkpoint(make_manager, store, hooks, blocking):
    manager = make_manager()
    manager.start()
    job_id = manager.submit("blocking", {}, request_id="req_1", owner_id="r1")
    assert blocking.started.wait(TIMEOUT)

    assert manager.cancel(request_id="req_1", owner_id="r1", source="researcher")

    outcome = hooks.wait_done(job_id)
    assert outcome.status == JobStatus.CANCELLED
    assert "cancelled by researcher" in outcome.error
    topics = [e["topic"] for e in store.events(job_id)]
    assert JobTopic.CANCEL_REQUESTED in topics


def test_cancel_checks_owner(make_manager, store, blocking):
    manager = make_manager()
    manager.start()
    job_id = manager.submit("blocking", {}, request_id="req_1", owner_id="r1")
    assert blocking.started.wait(TIMEOUT)

    assert (
        manager.cancel(request_id="req_1", owner_id="r2", source="researcher") is None
    )
    assert store.get(job_id)["status"] == "RUNNING"


def test_cancel_from_another_process_is_applied_by_loop(
    make_manager, node_db_path, tmp_path, hooks, blocking
):
    manager = make_manager()
    manager.start()
    job_id = manager.submit("blocking", {})
    assert blocking.started.wait(TIMEOUT)

    cli = JobStore(node_db_path, str(tmp_path / "var" / "jobs"))
    cli.request_cancel(job_id, source="node_cli", reason="operator")

    outcome = hooks.wait_done(job_id)
    assert outcome.status == JobStatus.CANCELLED
    assert "cancelled by node_cli: operator" in outcome.error


def test_wait_returns_outcome_of_submitted_job(make_manager):
    manager = make_manager()
    manager.start()

    job_id = manager.submit("echo", {"x": 1})
    outcome = manager.wait(job_id, timeout=TIMEOUT)

    assert outcome.job_id == job_id
    assert outcome.status == JobStatus.SUCCEEDED
    assert outcome.result == {"echo": {"x": 1}, "current": True}
    assert manager._waiters == {}


def test_wait_on_ended_job_returns_at_once(make_manager, hooks):
    manager = make_manager()
    manager.start()
    job_id = manager.submit("fail", {})
    hooks.wait_done(job_id)

    outcome = manager.wait(job_id, timeout=0)

    assert outcome.status == JobStatus.FAILED
    assert outcome.error == "boom"


def test_wait_returns_on_cancel(make_manager, blocking):
    manager = make_manager()
    manager.start()
    job_id = manager.submit("blocking", {})
    assert blocking.started.wait(TIMEOUT)

    threading.Timer(0.1, manager.cancel, (job_id,), {"source": "user"}).start()
    outcome = manager.wait(job_id, timeout=TIMEOUT)

    assert outcome.status == JobStatus.CANCELLED


def test_wait_times_out(make_manager, blocking):
    manager = make_manager()
    manager.start()
    job_id = manager.submit("blocking", {})

    assert manager.wait(job_id, timeout=0.1) is None


def test_wait_refuses_unknown_job(make_manager):
    with pytest.raises(FedbiomedTaskQueueError, match="Unknown job"):
        make_manager().wait("job_nope", timeout=0)


def test_recover_publishes_final_status(make_manager, store):
    job = store.create("echo", {})

    jobs = make_manager().recover()

    assert [j["job_id"] for j in jobs] == [job["job_id"]]
    assert _statuses(store, job["job_id"]) == ["INTERRUPTED"]


def test_shutdown_interrupts_running_jobs(make_manager, store, hooks, blocking):
    manager = make_manager()
    manager.start()
    job_id = manager.submit("blocking", {})
    assert blocking.started.wait(TIMEOUT)

    manager.shutdown("node stopped")

    row = store.get(job_id)
    assert row["status"] == "INTERRUPTED"
    assert row["error"] == "node stopped"
    assert blocking.ended.wait(TIMEOUT)
    time.sleep(0.1)
    assert job_id not in hooks.done
    with pytest.raises(FedbiomedTaskQueueError, match="shut down"):
        manager.submit("echo", {})


def test_job_that_exits_is_done_and_keeps_its_worker(make_manager, hooks):
    """`on_done` is what answers the researcher"""
    manager = make_manager(slots={"default": 1})
    manager.start()
    workers = dict(manager._workers)

    exit_id = manager.submit("exit", {})
    echo_id = manager.submit("echo", {})

    assert hooks.wait_done(exit_id).status == JobStatus.FAILED
    assert hooks.wait_done(echo_id).status == JobStatus.SUCCEEDED
    assert manager._workers == workers


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_dead_worker_is_restarted(mocker, make_manager, store, hooks):
    claim = store.claim
    died = threading.Event()

    def claim_dying_once(*args):
        if not died.is_set():
            died.set()
            raise SystemExit
        return claim(*args)

    mocker.patch.object(store, "claim", side_effect=claim_dying_once)
    manager = make_manager(slots={"default": 1})
    manager.start()
    assert died.wait(TIMEOUT)

    echo_id = manager.submit("echo", {})

    assert hooks.wait_done(echo_id).status == JobStatus.SUCCEEDED


def test_serve_runs_until_shutdown(make_manager, hooks):
    manager = make_manager()
    thread = threading.Thread(target=manager.serve, daemon=True)
    thread.start()

    job_id = manager.submit("echo", {})
    assert hooks.wait_done(job_id).status == JobStatus.SUCCEEDED

    manager.shutdown("done")
    thread.join(TIMEOUT)
    assert not thread.is_alive()


def test_serve_runs_the_loop_out_of_the_calling_thread(mocker, make_manager, store):
    """Else a signal handler of the caller could wait for a lock the loop holds"""
    loop_threads = []
    mocker.patch.object(
        store,
        "pending_cancels",
        side_effect=lambda: loop_threads.append(threading.current_thread()) or [],
    )
    manager = make_manager()
    thread = threading.Thread(target=manager.serve, daemon=True)
    thread.start()

    _wait_for(lambda: loop_threads)

    assert thread not in loop_threads


# Event bus


def test_job_events_go_through_bus(make_manager, store, hooks):
    bus = EventBus(store)
    manager = make_manager(events=bus)
    manager.start()

    job_id = manager.submit("echo", {})
    hooks.wait_done(job_id)

    assert bus.flush(job_id)
    assert _statuses(store, job_id) == ["QUEUED", "RUNNING", "SUCCEEDED"]


def test_logs_reach_subscribers_before_on_done(store, router):
    bus = EventBus(store)
    order = []

    def slow(event):
        time.sleep(0.2)
        order.append(event["topic"])

    bus.subscribe(slow, topic=JobTopic.LOG)
    done = threading.Event()

    def on_done(job, outcome):
        order.append("done")
        done.set()

    manager = JobManager(store, router, events=bus, on_done=on_done, poll_interval=0.05)
    try:
        manager.start()
        manager.submit("job_log", {})
        assert done.wait(TIMEOUT)
    finally:
        manager.shutdown("test end")
        bus.close()

    assert order == [JobTopic.LOG_SCALAR, "done"]


def test_interrupted_event_carries_job_ids(make_manager, store, blocking):
    bus = EventBus(store)
    received = []
    bus.subscribe(received.append, topic=JobTopic.STATUS)
    manager = make_manager(events=bus)
    manager.start()
    job_id = manager.submit("blocking", {}, owner_id="r1")
    assert blocking.started.wait(TIMEOUT)

    manager.shutdown("node stopped")

    assert bus.flush(job_id)
    [event] = [e for e in received if e["data"]["status"] == "INTERRUPTED"]
    assert (event["job_id"], event["kind"], event["owner_id"]) == (
        job_id,
        "blocking",
        "r1",
    )
