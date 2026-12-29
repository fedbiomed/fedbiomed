"""Training rounds: a train request in, feedback and a train reply out."""

import torch
from fedbiomed.common.message import ErrorMessage, FeedbackMessage, TrainReply

from functional.node.harness import requests as rq
from functional.node.harness.flows import approve
from functional.node.harness.training_plans import (
    ExitingTP,
    FailingTP,
    TinyRegressionTP,
)


def _train(researcher, request, timeout=60):
    reply = researcher.ask(request, timeout=timeout)
    assert reply.request_id == request.request_id
    return reply


def test_round_trains_the_model_and_reports_feedback_before_the_reply(
    node, researcher, csv_dataset, approved_tp
):
    request = rq.train(approved_tp, csv_dataset.dataset_id)

    reply = _train(researcher, request)

    assert isinstance(reply, TrainReply), reply
    assert reply.success, reply.msg
    assert reply.researcher_id == rq.RESEARCHER_ID
    assert reply.experiment_id == rq.EXPERIMENT_ID
    assert reply.dataset_id == csv_dataset.dataset_id
    assert (reply.node_id, reply.node_name) == (
        node.node_id,
        node.node_name,
    )
    assert reply.encrypted is False
    assert reply.state_id is not None
    assert reply.sample_size == len(csv_dataset.frame)
    assert {"rtime_training", "ptime_training"} <= set(reply.timing)

    assert set(reply.params) == set(request.params)
    for name, sent in request.params.items():
        assert reply.params[name].shape == sent.shape
    assert any(
        not torch.equal(reply.params[name], sent)
        for name, sent in request.params.items()
    ), "parameters did not change: no training happened"

    log = researcher.messages()
    feedback = researcher.feedback(rq.EXPERIMENT_ID)
    assert feedback, "no training feedback"
    assert all(log.index(f) < log.index(reply) for f in feedback)
    for message in feedback:
        assert isinstance(message, FeedbackMessage)
        assert message.researcher_id == rq.RESEARCHER_ID
        assert message.scalar.node_id == node.node_id
        assert message.scalar.node_name == node.node_name
        assert message.scalar.train is True
        assert message.scalar.metric


def test_next_round_resumes_from_the_returned_state(
    node, researcher, csv_dataset, approved_tp
):
    first = _train(researcher, rq.train(approved_tp, csv_dataset.dataset_id))

    second = _train(
        researcher,
        rq.train(
            approved_tp, csv_dataset.dataset_id, state_id=first.state_id, round_=2
        ),
    )

    assert second.success, second.msg
    assert second.state_id is not None
    assert second.state_id != first.state_id


def test_round_without_training_succeeds_without_training(
    node, researcher, csv_dataset, approved_tp
):
    request = rq.train(approved_tp, csv_dataset.dataset_id, training=False)

    reply = _train(researcher, request)

    assert isinstance(reply, TrainReply)
    assert reply.success, reply.msg
    assert researcher.feedback(rq.EXPERIMENT_ID) == []


def test_round_on_an_unknown_dataset_is_an_error(node, researcher, approved_tp):
    reply = _train(researcher, rq.train(approved_tp, "dataset_does-not-exist"))

    assert isinstance(reply, ErrorMessage)
    assert reply.errnum == "FB313"
    assert reply.researcher_id == rq.RESEARCHER_ID


def test_round_with_an_unregistered_plan_is_refused(node, researcher, csv_dataset):
    reply = _train(researcher, rq.train(TinyRegressionTP, csv_dataset.dataset_id))

    assert isinstance(reply, TrainReply)
    assert not reply.success
    assert "not registered" in reply.msg


def test_round_with_a_pending_plan_is_refused(node, researcher, csv_dataset):
    researcher.ask(rq.approval(rq.source_of(TinyRegressionTP)))

    reply = _train(researcher, rq.train(TinyRegressionTP, csv_dataset.dataset_id))

    assert isinstance(reply, TrainReply)
    assert not reply.success
    assert "not approved" in reply.msg


def test_round_with_a_rejected_plan_is_refused(node, researcher, csv_dataset):
    reply = researcher.ask(rq.approval(rq.source_of(TinyRegressionTP)))
    node.reject_training_plan(reply.training_plan_id)

    reply = _train(researcher, rq.train(TinyRegressionTP, csv_dataset.dataset_id))

    assert isinstance(reply, TrainReply)
    assert not reply.success
    assert "not approved" in reply.msg


def test_round_naming_a_class_absent_from_the_plan_fails(
    node, researcher, csv_dataset, approved_tp
):
    request = rq.train(
        approved_tp, csv_dataset.dataset_id, training_plan_class="NoSuchPlan"
    )

    reply = _train(researcher, request)

    assert isinstance(reply, TrainReply)
    assert not reply.success


def test_round_whose_training_step_fails_reports_the_failure(
    node, researcher, csv_dataset
):
    approve(node, researcher, FailingTP)

    reply = _train(researcher, rq.train(FailingTP, csv_dataset.dataset_id))

    assert isinstance(reply, TrainReply)
    assert not reply.success
    assert "Cannot train model in round" in reply.msg


def test_training_plan_that_exits_is_answered_and_the_node_keeps_training(
    node, researcher, csv_dataset, approved_tp
):
    approve(node, researcher, ExitingTP)
    request = rq.train(ExitingTP, csv_dataset.dataset_id)

    reply = _train(researcher, request)

    assert isinstance(reply, ErrorMessage), reply
    assert reply.errnum == "FB300"
    assert node.job_of(request.request_id)["status"] == "FAILED"
    reply = _train(researcher, rq.train(approved_tp, csv_dataset.dataset_id))
    assert reply.success, reply.msg


def test_node_without_approval_trains_an_unregistered_plan(
    start_node, researcher, regression_data
):
    node = start_node(training_plan_approval=False)
    dataset_id = node.add_csv_dataset(regression_data.path, ["functional"])

    reply = _train(researcher, rq.train(TinyRegressionTP, dataset_id))

    assert isinstance(reply, TrainReply)
    assert reply.success, reply.msg
