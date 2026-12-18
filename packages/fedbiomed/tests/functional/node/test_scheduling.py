"""Order and availability: what a running training must not change.

A `GatedTP` training blocks in its first step until the test opens its gate,
which holds the node in a known "training in progress" state.
"""

from fedbiomed.common.message import ListReply, PingReply, SearchReply, TrainReply
from functional.node.harness import gate
from functional.node.harness import requests as rq
from functional.node.harness.flows import approve
from functional.node.harness.training_plans import GatedTP

TRAINING_TIMEOUT = 60


def _gated_train(dataset_id):
    key = gate.new_gate()
    return key, rq.train(GatedTP, dataset_id, model_args={"gate": key})


def test_quick_requests_are_answered_while_a_training_runs(
    node, researcher, csv_dataset
):
    approve(node, researcher, GatedTP)
    key, train = _gated_train(csv_dataset.dataset_id)
    researcher.deliver(train)
    assert gate.wait_entered(key, TRAINING_TIMEOUT), "training never started"

    assert isinstance(researcher.ask(rq.ping()), PingReply)
    assert isinstance(researcher.ask(rq.search(["functional"])), SearchReply)
    assert isinstance(researcher.ask(rq.list_datasets()), ListReply)
    assert researcher.messages_for(train.request_id) == []

    gate.open_gate(key)
    reply = researcher.reply_to(train, TRAINING_TIMEOUT)
    assert isinstance(reply, TrainReply)
    assert reply.success, reply.msg


def test_trainings_run_one_at_a_time_in_arrival_order(node, researcher, csv_dataset):
    approve(node, researcher, GatedTP)
    first_key, first = _gated_train(csv_dataset.dataset_id)
    second_key, second = _gated_train(csv_dataset.dataset_id)

    researcher.deliver(first)
    researcher.deliver(second)

    assert gate.wait_entered(first_key, TRAINING_TIMEOUT), "first never started"
    assert not gate.wait_entered(second_key, 1), "second ran alongside the first"

    gate.open_gate(first_key)
    first_reply = researcher.reply_to(first, TRAINING_TIMEOUT)
    assert gate.wait_entered(second_key, TRAINING_TIMEOUT), "second never started"
    assert researcher.messages_for(second.request_id) == []

    gate.open_gate(second_key)
    second_reply = researcher.reply_to(second, TRAINING_TIMEOUT)

    assert first_reply.success and second_reply.success
    log = researcher.messages()
    assert log.index(first_reply) < log.index(second_reply)
