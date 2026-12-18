"""Messages the node cannot serve are answered with a protocol error.

The error carries the request's id, so the researcher ends that request at once
instead of waiting for it to time out.
"""

from fedbiomed.common.message import ErrorMessage, PingReply
from functional.node.harness import requests as rq


def _protocol_error_for(researcher, request_id):
    return researcher.wait_for(
        lambda m: isinstance(m, ErrorMessage) and m.errnum == "FB301",
        what="FB301 error",
    ), request_id


def _assert_still_serving(researcher):
    assert isinstance(researcher.ask(rq.ping()), PingReply)


def test_malformed_request_is_answered_with_a_protocol_error(node, researcher):
    payload = rq.search(["functional"]).to_dict()
    del payload["tags"]  # required field

    researcher.deliver_raw(payload)

    error, request_id = _protocol_error_for(researcher, payload["request_id"])
    assert error.request_id == request_id
    assert error.researcher_id == rq.RESEARCHER_ID
    assert error.node_id == node.get_node_id()
    _assert_still_serving(researcher)


def test_incompatible_protocol_version_is_answered_with_a_protocol_error(
    node, researcher
):
    payload = rq.ping().to_dict()
    payload["protocol_version"] = "99.0"

    researcher.deliver_raw(payload)

    error, request_id = _protocol_error_for(researcher, payload["request_id"])
    assert error.request_id == request_id
    _assert_still_serving(researcher)


def test_message_that_is_not_a_request_is_answered_with_a_protocol_error(
    node, researcher
):
    not_a_request = PingReply(
        researcher_id=rq.RESEARCHER_ID,
        node_id="another-node",
        node_name="another-node",
        request_id=rq.request_id(),
    )

    researcher.deliver(not_a_request)

    error, request_id = _protocol_error_for(researcher, not_a_request.request_id)
    assert error.request_id == request_id
    _assert_still_serving(researcher)
