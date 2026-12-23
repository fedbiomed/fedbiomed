from unittest.mock import MagicMock

import pytest
from fedbiomed.common.jobs import JobTopic
from fedbiomed.common.message import FeedbackMessage
from fedbiomed.node.jobs import FeedbackForwarder

SCALAR = {
    "node_id": "node-id",
    "node_name": "node-name",
    "experiment_id": "experiment-id",
    "train": True,
    "test": False,
    "test_on_global_updates": False,
    "test_on_local_updates": False,
    "metric": {"loss": 0.5},
    "iteration": 1,
    "epoch": 1,
    "num_samples_trained": 10,
    "total_samples": 10,
    "batch_samples": 10,
    "num_batches": 1,
}


def _event(topic, data):
    return {"topic": topic, "data": data, "job_id": "job_1", "owner_id": "researcher"}


@pytest.fixture
def send():
    return MagicMock()


def test_scalar_event_is_sent_as_scalar_feedback(send):
    FeedbackForwarder(send)(_event(JobTopic.LOG_SCALAR, SCALAR))

    (feedback,) = send.call_args.args
    assert isinstance(feedback, FeedbackMessage)
    assert feedback.researcher_id == "researcher"
    assert feedback.log is None
    assert feedback.scalar.metric == {"loss": 0.5}
    assert feedback.scalar.experiment_id == "experiment-id"


def test_log_event_is_sent_as_log_feedback(send):
    log = {"node_id": "node-id", "level": "INFO", "msg": "hello"}

    FeedbackForwarder(send)(_event(JobTopic.LOG, log))

    (feedback,) = send.call_args.args
    assert isinstance(feedback, FeedbackMessage)
    assert feedback.researcher_id == "researcher"
    assert feedback.scalar is None
    assert (feedback.log.level, feedback.log.msg) == ("INFO", "hello")


def test_other_topics_are_ignored(send):
    FeedbackForwarder(send)(_event("job.log.other", {}))
    FeedbackForwarder(send)(_event(JobTopic.STATUS, {"status": "RUNNING"}))

    send.assert_not_called()
