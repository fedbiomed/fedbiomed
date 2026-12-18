"""Overlay messages from another node: what the node answers, and what it drops.

No researcher request is involved: the node serves the other node's requests on
its own, and must neither answer nor stall on a message it cannot trust.
"""

import uuid

from fedbiomed.common.constants import REQUEST_PREFIX
from fedbiomed.common.message import (
    ChannelSetupReply,
    ChannelSetupRequest,
    KeyReply,
    KeyRequest,
    OverlayMessage,
    PingReply,
)
from fedbiomed.common.serializer import Serializer
from functional.node.harness import requests as rq


def _request_id() -> str:
    return REQUEST_PREFIX + str(uuid.uuid4())


def _channel_setup_request(peer, node, node_id=None):
    return ChannelSetupRequest(
        request_id=_request_id(),
        node_id=node_id or peer.get_peer_id(),
        dest_node_id=node.get_node_id(),
    )


def _key_request(peer, node, secagg_id="secagg_unknown"):
    return KeyRequest(
        request_id=_request_id(),
        node_id=peer.get_peer_id(),
        dest_node_id=node.get_node_id(),
        secagg_id=secagg_id,
    )


def _assert_node_still_serving(researcher, peer, node):
    """The node answers the researcher, and a fresh channel setup from the peer."""
    assert isinstance(researcher.ask(rq.ping()), PingReply)
    request = _channel_setup_request(peer, node)
    peer.send_inner(request, setup=True)
    peer.wait_for(
        lambda r: isinstance(r.inner, ChannelSetupReply)
        and r.inner.request_id == request.request_id,
        10,
        "answer to a fresh channel setup",
    )


def _replies_to_peer(peer, *types):
    return [r for r in peer.all_received() if isinstance(r.inner, types)]


def test_channel_setup_request_is_answered_with_the_node_public_key(
    node, researcher, peer
):
    request = _channel_setup_request(peer, node)

    peer.send_inner(request, setup=True)

    answer = peer.received(ChannelSetupReply)
    assert answer.overlay.setup is True
    assert (answer.overlay.salt, answer.overlay.nonce) == (b"", b"")
    assert answer.overlay.node_id == node.get_node_id()
    assert answer.overlay.dest_node_id == peer.get_peer_id()
    assert answer.overlay.researcher_id == rq.RESEARCHER_ID
    assert answer.inner.request_id == request.request_id
    assert answer.inner.public_key.startswith(b"-----BEGIN PUBLIC KEY-----")


def test_key_request_for_a_context_never_set_up_is_not_answered(node, researcher, peer):
    peer.send_inner(_key_request(peer, node))

    # The node keeps serving while the request waits for a setup that never comes
    assert isinstance(researcher.ask(rq.ping()), PingReply)
    researcher.assert_silent(
        lambda m: isinstance(m, OverlayMessage) and not m.setup,
        within=2,
        what="encrypted answer to the key request",
    )
    assert _replies_to_peer(peer, KeyReply) == []


def test_tampered_payload_is_dropped(node, researcher, peer):
    overlay = peer.overlay_for(_key_request(peer, node))
    tampered = bytearray(overlay.overlay)
    tampered[len(tampered) // 2] ^= 0xFF
    overlay.overlay = bytes(tampered)

    researcher.deliver(overlay)

    researcher.assert_silent(
        lambda m: isinstance(m, OverlayMessage) and not m.setup,
        within=2,
        what="answer to a tampered message",
    )
    _assert_node_still_serving(researcher, peer, node)


def test_application_message_sent_as_channel_setup_is_dropped(node, researcher, peer):
    request = _key_request(peer, node)
    overlay = OverlayMessage(
        researcher_id=rq.RESEARCHER_ID,
        node_id=peer.get_peer_id(),
        dest_node_id=node.get_node_id(),
        overlay=Serializer.dumps(request.to_dict()),
        setup=True,
        salt=b"",
        nonce=b"",
    )

    researcher.deliver(overlay)

    researcher.assert_silent(
        lambda m: isinstance(m, OverlayMessage),
        within=2,
        what="answer to a plaintext application message",
    )
    _assert_node_still_serving(researcher, peer, node)


def test_message_claiming_another_sender_is_dropped(node, researcher, peer):
    forged = _channel_setup_request(peer, node, node_id="NODE_someone-else")
    overlay = OverlayMessage(
        researcher_id=rq.RESEARCHER_ID,
        node_id=peer.get_peer_id(),
        dest_node_id=node.get_node_id(),
        overlay=Serializer.dumps(forged.to_dict()),
        setup=True,
        salt=b"",
        nonce=b"",
    )

    researcher.deliver(overlay)

    researcher.assert_silent(
        lambda m: isinstance(m, OverlayMessage),
        within=2,
        what="answer to a message with a forged sender",
    )
    _assert_node_still_serving(researcher, peer, node)
