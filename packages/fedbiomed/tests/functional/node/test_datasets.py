"""Ping, search and list: what the researcher learns about the node and its data."""

from fedbiomed.common.message import ListReply, PingReply, SearchReply
from functional.node.harness import requests as rq


def test_ping_is_answered_with_the_node_identity(node, researcher):
    request = rq.ping()

    reply = researcher.ask(request)

    assert isinstance(reply, PingReply)
    assert reply.request_id == request.request_id
    assert reply.researcher_id == rq.RESEARCHER_ID
    assert reply.node_id == node.get_node_id()
    assert reply.node_name == node.get_node_name()


def test_search_returns_the_dataset_carrying_the_tag_without_its_path(
    node, researcher, csv_dataset
):
    request = rq.search(["functional"])

    reply = researcher.ask(request)

    assert isinstance(reply, SearchReply)
    assert reply.request_id == request.request_id
    assert reply.node_id == node.get_node_id()
    assert reply.count == 1
    (dataset,) = reply.databases
    assert dataset["dataset_id"] == csv_dataset.dataset_id
    assert dataset["data_type"] == "csv"
    assert set(dataset["tags"]) == {"functional", "csv"}
    assert "path" not in dataset


def test_search_without_match_returns_nothing(node, researcher, csv_dataset):
    reply = researcher.ask(rq.search(["no-such-tag"]))

    assert isinstance(reply, SearchReply)
    assert reply.count == 0
    assert reply.databases == []


def test_list_returns_every_dataset_without_its_path(node, researcher, csv_dataset):
    request = rq.list_datasets()

    reply = researcher.ask(request)

    assert isinstance(reply, ListReply)
    assert reply.success
    assert reply.request_id == request.request_id
    assert reply.count == 1
    assert [d["dataset_id"] for d in reply.databases] == [csv_dataset.dataset_id]
    assert all("path" not in d for d in reply.databases)


def test_list_of_a_node_without_data_is_empty(node, researcher):
    reply = researcher.ask(rq.list_datasets())

    assert isinstance(reply, ListReply)
    assert reply.success
    assert (reply.count, reply.databases) == (0, [])
