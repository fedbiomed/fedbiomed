import os
import stat
import threading
from datetime import datetime, timedelta, timezone

import pytest
from fedbiomed.common.db import DatabaseEntry, get_database, utc_iso
from fedbiomed.common.exceptions import FedbiomedError, FedbiomedTaskQueueError
from fedbiomed.common.jobs import JobEntry, JobStatus, JobStore
from sqlalchemy import ForeignKey
from sqlalchemy.orm import Mapped, mapped_column


@pytest.fixture
def jobs_dir(tmp_path):
    return str(tmp_path / "var" / "jobs")


@pytest.fixture
def store(node_db_path, jobs_dir):
    return JobStore(node_db_path, jobs_dir)


def _age(node_db_path, job_id, days):
    """Moves the `finished_at` of a job `days` back."""
    past = utc_iso(datetime.now(timezone.utc) - timedelta(days=days))
    with get_database(node_db_path).transaction() as session:
        session.get(JobEntry, job_id).finished_at = past


# create


def test_create_records_job_and_payload(store):
    job = store.create(
        "TrainRequest",
        {"x": [1, 2]},
        queue="long",
        request_id="req_1",
        owner_id="researcher_1",
        experiment_id="exp_1",
        meta={"round": 1},
    )

    assert job["job_id"].startswith("job_")
    assert job["status"] == JobStatus.QUEUED.value
    assert job["queue"] == "long"
    assert job["job_version"]
    assert os.path.isfile(job["payload_path"])
    mode = stat.S_IMODE(os.stat(job["workspace"]).st_mode)
    assert mode == 0o700
    assert store.load_payload(job) == {"x": [1, 2]}
    assert store.get(job["job_id"]) == job


def test_create_without_payload(store):
    job = store.create("PingRequest")

    assert "payload_path" not in job
    assert store.load_payload(job) is None


def test_create_running_sets_started_at(store):
    job = store.create("SearchRequest", status=JobStatus.RUNNING)

    assert job["status"] == "RUNNING"
    assert job["started_at"] == job["created_at"]


def test_create_refuses_terminal_status(store):
    with pytest.raises(FedbiomedTaskQueueError, match="FB603"):
        store.create("PingRequest", status=JobStatus.SUCCEEDED)


def test_create_removes_workspace_when_payload_fails(store, jobs_dir):
    with pytest.raises(FedbiomedError):
        store.create("PingRequest", object())

    assert os.listdir(jobs_dir) == []
    assert store.list() == []


# claim


def test_claim_takes_oldest_of_its_queues(store):
    first = store.create("A", queue="long")
    second = store.create("B", queue="long")
    other = store.create("C", queue="immediate")

    claimed = store.claim("w1", queues=["long"])
    assert claimed["job_id"] == first["job_id"]
    assert claimed["status"] == "RUNNING"
    assert claimed["worker_id"] == "w1"
    assert claimed["started_at"]

    assert store.claim("w1", queues=["long"])["job_id"] == second["job_id"]
    assert store.claim("w1", queues=["long"]) is None
    assert store.claim("w2")["job_id"] == other["job_id"]
    assert store.claim("w2") is None


def test_claim_skips_jobs_flagged_for_cancel(store):
    flagged = store.create("A")
    waiting = store.create("B")
    store.request_cancel(flagged["job_id"], source="node_cli")

    assert store.claim("w")["job_id"] == waiting["job_id"]
    assert store.claim("w") is None


def test_each_job_is_claimed_once_across_threads(store):
    created = {store.create("A")["job_id"] for _ in range(20)}
    claimed, lock = [], threading.Lock()

    def worker(name):
        while (job := store.claim(name)) is not None:
            with lock:
                claimed.append(job["job_id"])

    threads = [threading.Thread(target=worker, args=(f"w{i}",)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert sorted(claimed) == sorted(created)


# update / finish


def test_update_is_compare_and_set(store):
    job_id = store.create("A")["job_id"]

    assert store.update(job_id, {JobStatus.QUEUED}, progress={"epoch": 1})
    assert store.get(job_id)["progress"] == {"epoch": 1}
    assert not store.update(job_id, {JobStatus.RUNNING}, progress={"epoch": 2})
    assert store.get(job_id)["progress"] == {"epoch": 1}


def test_update_refuses_unknown_fields(store):
    job_id = store.create("A")["job_id"]

    with pytest.raises(FedbiomedTaskQueueError, match="FB603"):
        store.update(job_id, {JobStatus.QUEUED}, kind="B")


def test_finish_saves_result_and_cleans_inputs(store):
    job = store.create("A", {"in": 1})
    store.claim("w")
    workdir = store.workdir(job["job_id"])
    open(os.path.join(workdir, "tmp.txt"), "w").close()

    assert store.finish(job["job_id"], JobStatus.SUCCEEDED, result={"out": 2})

    done = store.get(job["job_id"])
    assert done["status"] == "SUCCEEDED"
    assert done["finished_at"]
    assert store.load_result(job["job_id"]) == {"out": 2}
    assert not os.path.exists(job["payload_path"])
    assert not os.path.exists(workdir)
    assert os.listdir(job["workspace"]) == [JobStore.RESULT_FILE]


def test_finish_of_ended_job_changes_nothing(store):
    job_id = store.create("A")["job_id"]
    assert store.finish(job_id, JobStatus.CANCELLED)

    assert not store.finish(job_id, JobStatus.SUCCEEDED, result={"late": True})
    job = store.get(job_id)
    assert job["status"] == "CANCELLED"
    assert store.load_result(job_id) is None
    assert os.listdir(job["workspace"]) == []


def test_finish_refuses_active_status(store):
    job_id = store.create("A")["job_id"]

    with pytest.raises(FedbiomedTaskQueueError, match="FB603"):
        store.finish(job_id, JobStatus.RUNNING)


def test_finish_stores_error(store):
    job_id = store.create("A")["job_id"]
    store.finish(job_id, "FAILED", error="boom")

    assert store.get(job_id)["error"] == "boom"


# cancel


def test_request_cancel_by_job_id_keeps_first_request(store):
    job_id = store.create("A")["job_id"]

    job = store.request_cancel(job_id, source="node_cli", reason="first")
    assert job["cancel_source"] == "node_cli"
    assert job["cancel_requested_at"]

    again = store.request_cancel(job_id, source="node_gui", reason="second")
    assert again["cancel_source"] == "node_cli"
    assert again["cancel_reason"] == "first"


def test_request_cancel_by_request_id_checks_owner(store):
    job_id = store.create("A", request_id="req_1", owner_id="r1")["job_id"]

    assert (
        store.request_cancel(request_id="req_1", owner_id="r2", source="researcher")
        is None
    )
    job = store.request_cancel(request_id="req_1", owner_id="r1", source="researcher")
    assert job["job_id"] == job_id


def test_request_cancel_of_ended_or_unknown_job(store):
    job_id = store.create("A")["job_id"]
    store.finish(job_id, JobStatus.SUCCEEDED)

    assert store.request_cancel(job_id, source="node_cli") is None
    assert store.request_cancel("job_unknown", source="node_cli") is None
    with pytest.raises(FedbiomedTaskQueueError, match="FB603"):
        store.request_cancel(source="node_cli")


def test_cancel_from_another_store_is_pending(store, node_db_path, jobs_dir):
    job_id = store.create("A")["job_id"]
    store.claim("w")

    JobStore(node_db_path, jobs_dir).request_cancel(job_id, source="node_cli")

    assert [j["job_id"] for j in store.pending_cancels()] == [job_id]
    store.finish(job_id, JobStatus.CANCELLED)
    assert store.pending_cancels() == []


# recover


def test_recover_ends_active_jobs(store):
    running = store.create("A", {"p": 1})["job_id"]
    queued = store.create("B")["job_id"]
    store.claim("w")  # the oldest: `running`
    flagged = store.create("C")["job_id"]
    store.request_cancel(flagged, source="node_cli")
    done = store.create("D")["job_id"]
    store.finish(done, JobStatus.SUCCEEDED)

    recovered = {j["job_id"]: j for j in store.recover()}

    assert set(recovered) == {queued, running, flagged}
    assert recovered[queued]["status"] == "INTERRUPTED"
    assert recovered[running]["status"] == "INTERRUPTED"
    assert recovered[flagged]["status"] == "CANCELLED"
    assert store.get(done)["status"] == "SUCCEEDED"
    assert not os.path.exists(
        os.path.join(store.workspace(running), JobStore.REQUEST_FILE)
    )
    assert store.recover() == []


# list / events


def test_list_filters_newest_first(store):
    a = store.create("A", owner_id="r1")["job_id"]
    b = store.create("B", owner_id="r2")["job_id"]
    c = store.create("A", owner_id="r1")["job_id"]
    store.finish(c, JobStatus.FAILED)

    assert [j["job_id"] for j in store.list()] == [c, b, a]
    assert [j["job_id"] for j in store.list(kind="A")] == [c, a]
    assert [j["job_id"] for j in store.list(owner_id="r2")] == [b]
    assert [j["job_id"] for j in store.list(status="FAILED")] == [c]
    assert [j["job_id"] for j in store.list(status=JobStatus.active())] == [b, a]
    assert len(store.list(limit=1)) == 1


def test_events_ordered_and_filtered(store):
    job_id = store.create("A")["job_id"]
    store.add_events(
        [
            {"job_id": job_id, "topic": "job.status", "data": {"status": "QUEUED"}},
            {"topic": "job.n2n.request_unserved", "data": {}},
            {"job_id": job_id, "topic": "job.progress", "data": {"epoch": 1}},
        ]
    )

    events = store.events(job_id)
    assert [e["topic"] for e in events] == ["job.status", "job.progress"]
    assert store.events(job_id, after_id=events[0]["event_id"]) == events[1:]
    assert [e["topic"] for e in store.events(None)] == ["job.n2n.request_unserved"]


def test_add_events_refuses_unknown_job(store):
    with pytest.raises(FedbiomedError, match="FB634"):
        store.add_events([{"job_id": "job_unknown", "topic": "job.status"}])


# purge


class _SideEntry(DatabaseEntry):
    __tablename__ = "TestJobSide"
    __security_log__ = DatabaseEntry.SecurityLog.NONE

    side_id: Mapped[int] = mapped_column(
        primary_key=True, autoincrement=True, init=False
    )
    job_id: Mapped[str] = mapped_column(ForeignKey("Jobs.job_id", ondelete="CASCADE"))


def test_purge_removes_old_ended_jobs_with_their_data(store, node_db_path):
    old = store.create("A")["job_id"]
    store.finish(old, JobStatus.SUCCEEDED, result={"r": 1})
    _age(node_db_path, old, 31)
    recent = store.create("B")["job_id"]
    store.finish(recent, JobStatus.SUCCEEDED)
    active = store.create("C")["job_id"]

    database = get_database(node_db_path)
    _SideEntry.__table__.create(database._engine)
    with database.transaction() as session:
        session.add(_SideEntry(job_id=old))
    store.add_events([{"job_id": old, "topic": "job.status"}])

    assert store.purge(older_than_days=30) == 1

    assert store.get(old) is None
    assert store.events(old) == []
    assert not os.path.exists(store.workspace(old))
    with database.transaction() as session:
        assert session.query(_SideEntry).count() == 0
    assert store.get(recent) is not None
    assert store.get(active) is not None
    assert store.purge(older_than_days=30) == 0


# versions and ids


def test_load_payload_of_incompatible_version(store, node_db_path):
    job = store.create("A", {"p": 1})
    with get_database(node_db_path).transaction() as session:
        session.get(JobEntry, job["job_id"]).job_version = "99"

    with pytest.raises(FedbiomedError, match="FB625"):
        store.load_payload(store.get(job["job_id"]))


@pytest.mark.parametrize("job_id", ["../etc", "job_/../x", "other_1", None])
def test_workspace_refuses_invalid_ids(store, job_id):
    with pytest.raises(FedbiomedTaskQueueError, match="FB603"):
        store.workspace(job_id)


def test_unknown_status_is_refused(store):
    with pytest.raises(FedbiomedTaskQueueError, match="FB603"):
        store.list(status="DONE")
