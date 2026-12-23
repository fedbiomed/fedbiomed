from unittest.mock import MagicMock

import pytest
from fedbiomed.common.exceptions import FedbiomedMessageError
from fedbiomed.common.jobs import CancelToken, JobContext, JobTopic
from fedbiomed.common.message import Scalar
from fedbiomed.node.history_monitor import HistoryMonitor

SCALAR_ARGS = {
    "metric": {"test": 123},
    "train": True,
    "test": False,
    "test_on_global_updates": False,
    "test_on_local_updates": False,
    "total_samples": 1234,
    "batch_samples": 12,
    "num_batches": 12,
    "iteration": 111,
    "epoch": 111,
}


@pytest.fixture
def publish():
    return MagicMock()


@pytest.fixture
def ctx(publish):
    job = {"job_id": "job_1", "owner_id": "researcher-id", "experiment_id": "1234"}
    return JobContext(
        job=job,
        workspace="unused",
        workdir="unused",
        cancel_token=CancelToken("job_1"),
        _publish=publish,
    )


@pytest.fixture
def history_monitor(ctx):
    return HistoryMonitor(ctx, node_id="test-node-id", node_name="test-node-name")


def test_history_monitor_takes_its_ids_from_the_job(history_monitor):
    assert history_monitor.experiment_id == "1234"
    assert history_monitor.researcher_id == "researcher-id"


def test_add_scalar_publishes_on_the_job(history_monitor, ctx, publish):
    """A scalar is published on its job's `job.log.scalar` topic, not sent"""
    assert history_monitor.add_scalar(**SCALAR_ARGS) is None

    publish.assert_called_once()
    topic, data, job = publish.call_args.args
    assert topic == JobTopic.LOG_SCALAR
    assert job is ctx.job
    scalar = Scalar(**data)
    assert (scalar.node_id, scalar.node_name) == ("test-node-id", "test-node-name")
    assert scalar.experiment_id == "1234"
    assert scalar.metric == {"test": 123}
    assert (scalar.iteration, scalar.epoch) == (111, 111)


def test_add_scalar_with_wrong_types_raises_and_publishes_nothing(
    history_monitor, publish
):
    """Wrong types fail the caller, as when the scalar was sent at once"""
    with pytest.raises(FedbiomedMessageError):
        history_monitor.add_scalar(**{**SCALAR_ARGS, "iteration": "111"})

    publish.assert_not_called()
