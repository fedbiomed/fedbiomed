"""Training plan approval: submitting a plan and asking for its status."""

from fedbiomed.common.message import ApprovalReply, TrainingPlanStatusReply
from functional.node.harness import requests as rq
from functional.node.harness.training_plans import TinyRegressionTP


def _status(researcher, source):
    request = rq.training_plan_status(source)
    reply = researcher.ask(request)
    assert isinstance(reply, TrainingPlanStatusReply)
    assert reply.request_id == request.request_id
    assert reply.success
    return reply


def test_status_of_an_unknown_plan_is_not_registered(node, researcher):
    reply = _status(researcher, rq.source_of(TinyRegressionTP))

    assert reply.approval_obligation is True
    assert reply.status == "Not Registered"
    assert reply.training_plan_id is None
    assert reply.experiment_id == rq.EXPERIMENT_ID
    assert reply.node_id == node.get_node_id()


def test_submitted_plan_is_pending_under_the_id_the_node_returned(node, researcher):
    source = rq.source_of(TinyRegressionTP)
    request = rq.approval(source)

    reply = researcher.ask(request)

    assert isinstance(reply, ApprovalReply)
    assert reply.success
    assert reply.request_id == request.request_id
    assert reply.training_plan_id.startswith("training_plan_")
    status = _status(researcher, source)
    assert status.status == "Pending"
    assert status.training_plan_id == reply.training_plan_id


def test_resubmitted_plan_keeps_its_id_and_is_not_duplicated(node, researcher):
    source = rq.source_of(TinyRegressionTP)
    first = researcher.ask(rq.approval(source))

    second = researcher.ask(rq.approval(source))

    assert second.success
    assert "Pending" in second.message
    assert second.training_plan_id == first.training_plan_id
    plans = node.get_node().tp_security_manager.list_training_plans(verbose=False)
    assert [p["training_plan_id"] for p in plans] == [first.training_plan_id]


def test_status_follows_the_operator_decision(node, researcher):
    source = rq.source_of(TinyRegressionTP)
    training_plan_id = researcher.ask(rq.approval(source)).training_plan_id

    node.approve_training_plan(training_plan_id)
    assert _status(researcher, source).status == "Approved"

    node.reject_training_plan(training_plan_id)
    assert _status(researcher, source).status == "Rejected"


def test_node_without_approval_reports_no_obligation(start_node, researcher):
    start_node(training_plan_approval=False)

    reply = _status(researcher, rq.source_of(TinyRegressionTP))

    assert reply.approval_obligation is False
