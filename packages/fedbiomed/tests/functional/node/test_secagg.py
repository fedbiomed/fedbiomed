"""Secure aggregation contexts: setting them up with another node, deleting them.

The other node is a scripted `FakePeer`: the node under test exchanges real,
encrypted overlay messages with it through the researcher relay.
"""

import uuid

from fedbiomed.common.constants import REQUEST_PREFIX, SecaggElementTypes
from fedbiomed.common.message import (
    AdditiveSSharingReply,
    AdditiveSSharingRequest,
    AdditiveSSSetupReply,
    ChannelSetupRequest,
    ErrorMessage,
    KeyReply,
    KeyRequest,
    PingReply,
    SecaggDeleteReply,
    SecaggReply,
)
from fedbiomed.common.secagg import DHKey, DHKeyAgreement
from functional.node.harness import requests as rq

DH = SecaggElementTypes.DIFFIE_HELLMAN.value
SERVER_KEY = SecaggElementTypes.SERVER_KEY.value


def _secagg_id() -> str:
    return f"secagg_{uuid.uuid4()}"


def _peer_request(peer, node, cls, secagg_id):
    return cls(
        request_id=REQUEST_PREFIX + str(uuid.uuid4()),
        node_id=peer.get_peer_id(),
        dest_node_id=node.get_node_id(),
        secagg_id=secagg_id,
    )


def _assert_error(reply, request, errnum, node):
    assert isinstance(reply, ErrorMessage), reply
    assert reply.request_id == request.request_id
    assert reply.researcher_id == rq.RESEARCHER_ID
    assert reply.errnum == errnum, reply.extra_msg
    # Errors go to the researcher: nothing of the node's file system may leak
    assert node.get_config().root not in reply.extra_msg, reply.extra_msg


# --- delete ---------------------------------------------------------------------


def test_deleting_a_missing_context_is_an_error(node, researcher):
    request = rq.secagg_delete(DH, _secagg_id())

    _assert_error(researcher.ask(request), request, "FB321", node)


def test_deleting_a_context_removes_it(node, researcher):
    secagg_id = _secagg_id()
    node.add_secagg_context(
        DH, secagg_id, rq.EXPERIMENT_ID, [node.get_node_id(), "other"], {"other": b"k"}
    )
    request = rq.secagg_delete(DH, secagg_id)

    reply = researcher.ask(request)

    assert isinstance(reply, SecaggDeleteReply), reply
    assert reply.success
    assert reply.request_id == request.request_id
    assert reply.secagg_id == secagg_id
    assert node.secagg_context(DH, secagg_id, rq.EXPERIMENT_ID) is None
    again = rq.secagg_delete(DH, secagg_id)
    _assert_error(researcher.ask(again), again, "FB321", node)


# --- setup ----------------------------------------------------------------------


def test_setup_with_too_few_parties_is_an_error(node, researcher):
    request = rq.secagg_setup(DH, _secagg_id(), [node.get_node_id()])

    _assert_error(researcher.ask(request), request, "FB318", node)


def test_diffie_hellman_setup_agrees_a_key_with_the_other_node(node, researcher, peer):
    secagg_id = _secagg_id()
    peer_key = DHKey()
    peer.on(
        KeyRequest,
        lambda req: KeyReply(
            request_id=req.request_id,
            node_id=peer.get_peer_id(),
            dest_node_id=req.node_id,
            secagg_id=req.secagg_id,
            public_key=peer_key.export_public_key(),
        ),
    )
    request = rq.secagg_setup(DH, secagg_id, [node.get_node_id(), peer.get_peer_id()])

    researcher.deliver(request)

    # The node opens a channel to the peer, then asks for its key
    setup = peer.received(ChannelSetupRequest)
    assert setup.overlay.setup is True
    assert (setup.overlay.salt, setup.overlay.nonce) == (b"", b"")
    key_request = peer.received(KeyRequest)
    assert key_request.overlay.setup is False
    assert key_request.inner.secagg_id == secagg_id
    assert key_request.overlay.researcher_id == rq.RESEARCHER_ID

    # As the other party, the peer asks the node for its key in turn
    peer.send_inner(_peer_request(peer, node, KeyRequest, secagg_id))
    node_key = peer.received(KeyReply).inner
    assert node_key.secagg_id == secagg_id

    reply = researcher.reply_to(request)
    assert isinstance(reply, SecaggReply), reply
    assert reply.success
    assert reply.secagg_id == secagg_id
    assert reply.node_id == node.get_node_id()

    context = node.secagg_context(DH, secagg_id, rq.EXPERIMENT_ID)
    agreed = DHKeyAgreement(
        node_u_id=peer.get_peer_id(),
        node_u_dh_key=peer_key,
        session_salt=bytes(secagg_id, "utf-8"),
    ).agree(node.get_node_id(), node_key.public_key)
    assert context["context"][peer.get_peer_id()] == agreed


def test_server_key_setup_shares_the_key_with_the_other_node(node, researcher, peer):
    secagg_id = _secagg_id()
    peer_share = 123456789
    peer.on(
        AdditiveSSharingRequest,
        lambda req: AdditiveSSharingReply(
            request_id=req.request_id,
            node_id=peer.get_peer_id(),
            dest_node_id=req.node_id,
            secagg_id=req.secagg_id,
            share=peer_share,
        ),
    )
    request = rq.secagg_setup(
        SERVER_KEY, secagg_id, [node.get_node_id(), peer.get_peer_id()], additive=True
    )

    researcher.deliver(request)

    assert peer.received(AdditiveSSharingRequest).inner.secagg_id == secagg_id
    peer.send_inner(_peer_request(peer, node, AdditiveSSharingRequest, secagg_id))
    share_for_peer = peer.received(AdditiveSSharingReply).inner.share

    reply = researcher.reply_to(request)
    assert isinstance(reply, AdditiveSSSetupReply), reply
    assert reply.success
    assert reply.secagg_id == secagg_id

    # The node kept server_key - share_for_peer and added the peer's share
    context = node.secagg_context(SERVER_KEY, secagg_id, rq.EXPERIMENT_ID)
    server_key = context["context"]["server_key"]
    assert reply.share == server_key - share_for_peer + peer_share


def test_setup_fails_when_the_other_node_does_not_answer(
    node, researcher, peer, short_n2n_timeout
):
    request = rq.secagg_setup(
        DH, _secagg_id(), [node.get_node_id(), peer.get_peer_id()]
    )

    _assert_error(researcher.ask(request, timeout=20), request, "FB318", node)
    assert isinstance(researcher.ask(rq.ping()), PingReply)
