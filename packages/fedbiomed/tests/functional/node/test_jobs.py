"""Requests run as recorded jobs, which the node operator can cancel.

The operator acts from another process (the node CLI or GUI): the harness reads
and flags jobs through a job store of its own on the node database.
"""

import time

from fedbiomed.common.message import ErrorMessage, PingReply, TrainReply

from functional.node.harness import gate
from functional.node.harness import requests as rq
from functional.node.harness.flows import approve
from functional.node.harness.training_plans import GatedTP

TRAINING_TIMEOUT = 60
# The node applies a cancel flagged by another process at its next loop tick (1 s)
CANCEL_APPLIED = 2.5


def _gated_train(dataset_id):
    key = gate.new_gate()
    return key, rq.train(GatedTP, dataset_id, model_args={"gate": key})


def _assert_cancelled(reply, request, node):
    assert isinstance(reply, ErrorMessage), reply
    assert reply.errnum == "FB328", reply.extra_msg
    assert reply.request_id == request.request_id
    assert reply.researcher_id == rq.RESEARCHER_ID
    assert "node_cli" in reply.extra_msg
    assert node.job_of(request.request_id)["status"] == "CANCELLED"


def test_requests_are_recorded_as_jobs_in_their_lane(
    node, researcher, csv_dataset, approved_tp
):
    ping = rq.ping()
    train = rq.train(approved_tp, csv_dataset.dataset_id)

    assert isinstance(researcher.ask(ping), PingReply)
    assert researcher.ask(train, timeout=TRAINING_TIMEOUT).success

    ping_job = node.job_of(ping.request_id)
    assert (ping_job["kind"], ping_job["queue"]) == ("PingRequest", "immediate")
    assert ping_job["status"] == "SUCCEEDED"
    assert ping_job["owner_id"] == rq.RESEARCHER_ID

    train_job = node.job_of(train.request_id)
    assert (train_job["kind"], train_job["queue"]) == ("TrainRequest", "long")
    assert train_job["status"] == "SUCCEEDED"
    assert train_job["experiment_id"] == rq.EXPERIMENT_ID
    assert train_job["meta"]["dataset_id"] == csv_dataset.dataset_id


def test_queued_training_cancelled_by_the_operator_never_runs(
    node, researcher, csv_dataset
):
    approve(node, researcher, GatedTP)
    first_key, first = _gated_train(csv_dataset.dataset_id)
    second_key, second = _gated_train(csv_dataset.dataset_id)
    researcher.deliver(first)
    researcher.deliver(second)
    assert gate.wait_entered(first_key, TRAINING_TIMEOUT), "first never started"

    assert node.cancel_job(second.request_id) is not None

    _assert_cancelled(researcher.reply_to(second), second, node)
    gate.open_gate(first_key)
    assert isinstance(researcher.reply_to(first, TRAINING_TIMEOUT), TrainReply)
    assert not gate.has_entered(second_key), "cancelled training ran"


def test_running_training_cancelled_by_the_operator_gets_fb328_not_its_reply(
    node, researcher, csv_dataset
):
    approve(node, researcher, GatedTP)
    key, train = _gated_train(csv_dataset.dataset_id)
    researcher.deliver(train)
    assert gate.wait_entered(key, TRAINING_TIMEOUT), "training never started"

    assert node.cancel_job(train.request_id) is not None
    time.sleep(CANCEL_APPLIED)
    gate.open_gate(key)

    _assert_cancelled(researcher.reply_to(train, TRAINING_TIMEOUT), train, node)
    assert researcher.messages_for(train.request_id) == [researcher.reply_to(train)], (
        "the training reply was sent too"
    )
    assert isinstance(researcher.ask(rq.ping()), PingReply)
