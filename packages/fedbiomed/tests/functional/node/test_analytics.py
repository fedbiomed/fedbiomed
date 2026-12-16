"""Federated analytics: the node computes the accumulators of requested statistics.

A mean is sent as its accumulators, count and sum; the researcher combines them
across nodes.
"""

import pytest

from fedbiomed.common.message import ErrorMessage, FAReply
from functional.node.harness import requests as rq


def test_statistics_are_computed_on_the_dataset(node, researcher, csv_dataset):
    request = rq.analytics(csv_dataset.dataset_id, ["count", "mean", "sum"])

    reply = researcher.ask(request, timeout=30)

    assert isinstance(reply, FAReply), reply
    assert reply.request_id == request.request_id
    assert reply.fa_id == request.fa_id
    assert reply.experiment_id == rq.EXPERIMENT_ID
    assert reply.node_id == node.get_node_id()
    assert reply.encrypted is False
    frame = csv_dataset.frame
    assert set(reply.output) == set(frame.columns)
    for column in frame.columns:
        assert int(reply.output[column]["count"]) == len(frame)
        assert float(reply.output[column]["sum"]) == pytest.approx(frame[column].sum())


def _analytics_error(researcher, request):
    reply = researcher.ask(request, timeout=30)
    assert isinstance(reply, ErrorMessage), reply
    assert reply.request_id == request.request_id
    assert reply.researcher_id == rq.RESEARCHER_ID
    assert reply.errnum == "FB325"
    return reply


def test_unsupported_statistic_is_an_error(node, researcher, csv_dataset):
    reply = _analytics_error(
        researcher, rq.analytics(csv_dataset.dataset_id, ["median"])
    )

    assert "median" in reply.extra_msg


def test_unknown_dataset_is_an_error(node, researcher):
    _analytics_error(researcher, rq.analytics("dataset_does-not-exist", ["count"]))


def test_node_forbidding_analytics_refuses_them(
    start_node, researcher, regression_data
):
    node = start_node(allow_federated_analytics=False)
    dataset_id = node.add_csv_dataset(regression_data.path, ["functional"])

    reply = _analytics_error(researcher, rq.analytics(dataset_id, ["count"]))

    assert "not allowed" in reply.extra_msg
