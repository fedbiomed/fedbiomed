"""Checks of the harness itself, before trusting what the other tests report."""

import sys

import pytest

from functional.node.harness import gate
from functional.node.harness import requests as rq
from functional.node.harness.training_plans import GatedTP


def test_node_answers_a_ping_through_the_fake_transport(node, researcher):
    reply = researcher.ask(rq.ping())

    assert type(reply).__name__ == "PingReply"


def test_closed_gate_raises_on_timeout(monkeypatch):
    """A closed gate must stop the training step when the wait expires."""
    monkeypatch.setattr(gate, "MAX_WAIT", 0)
    key = gate.new_gate()

    with pytest.raises(TimeoutError, match=key):
        gate.wait(key)


def test_training_plan_source_shares_the_gate_module_with_the_test():
    """A gated plan imported on the node must wait on the gates the test opens."""
    source = rq.source_of(GatedTP)
    namespace: dict = {}
    exec(compile(source, "<training plan>", "exec"), namespace)  # noqa: S102

    assert namespace["gate"] is sys.modules["functional.node.harness.gate"]
    assert namespace["gate"] is gate
