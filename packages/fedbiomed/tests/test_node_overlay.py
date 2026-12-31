import asyncio
from unittest.mock import MagicMock

import pytest
from cryptography.hazmat.backends import default_backend
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms
from fedbiomed.common.db_migrations import upgrade_database
from fedbiomed.common.exceptions import FedbiomedNodeToNodeError
from fedbiomed.common.message import (
    ChannelSetupReply,
    ChannelSetupRequest,
    InnerMessage,
    KeyRequest,
    Message,
    OverlayMessage,
)
from fedbiomed.common.secagg._dh import DHKey
from fedbiomed.common.serializer import Serializer
from fedbiomed.node.requests._overlay import OverlayChannel, _ChannelKeys
from fedbiomed.transport.controller import GrpcController

_MODULE = "fedbiomed.node.requests._overlay"
_NODES = ("node-1", "node-2")
_KEY_REQUEST = KeyRequest(
    node_id="node-1", dest_node_id="node-2", request_id="request-1", secagg_id="s-1"
)
_SETUP_REQUEST = ChannelSetupRequest(
    node_id="node-1", dest_node_id="node-2", request_id="request-1"
).to_dict()
_SETUP_REQUEST_PAYLOAD = Serializer.dumps(_SETUP_REQUEST)
_NONCE = b"n" * 16


@pytest.fixture
def grpc_clients():
    return {node_id: MagicMock(spec=GrpcController) for node_id in _NODES}


@pytest.fixture
def nodes(grpc_clients, tmp_path):
    """Channels of two nodes, each setup request answered by the peer's public key.

    A request to any other node gets no answer.
    """
    channels = {}
    for node_id, grpc in grpc_clients.items():
        db_path = str(tmp_path / f"{node_id}.sqlite")
        upgrade_database(db_path, "NODE")
        channels[node_id] = OverlayChannel(node_id, db_path, grpc)

    def send(overlay_msg):
        async def answer(peer):
            request_id = Serializer.loads(overlay_msg.overlay)["request_id"]
            public_key = await peer.get_local_public_key(overlay_msg.node_id)
            await channels[overlay_msg.node_id].set_distant_key(
                overlay_msg.dest_node_id, public_key, request_id
            )

        if overlay_msg.dest_node_id in channels:
            asyncio.create_task(answer(channels[overlay_msg.dest_node_id]))

    for grpc in grpc_clients.values():
        grpc.send.side_effect = send
    return channels


def _overlay(overlay, salt=b"", nonce=b"", setup=True, **changes):
    """Overlay from node-1 to node-2; `changes` override its fields."""
    fields = {
        "researcher_id": "researcher",
        "node_id": "node-1",
        "dest_node_id": "node-2",
        "overlay": overlay,
        "setup": setup,
        "salt": salt,
        "nonce": nonce,
    }
    return OverlayMessage(**{**fields, **changes})


def _encrypt(payload: bytes, key: bytes, nonce: bytes) -> bytes:
    encryptor = Cipher(
        algorithms.ChaCha20(key, nonce), mode=None, backend=default_backend()
    ).encryptor()
    return encryptor.update(payload) + encryptor.finalize()


def _signed(signing_key: DHKey) -> bytes:
    message = _KEY_REQUEST.to_dict()
    signature = signing_key.private_key.sign(
        Serializer.dumps(message), ec.ECDSA(hashes.SHA256())
    )
    return Serializer.dumps({"message": message, "signature": signature})


@pytest.mark.asyncio
async def test_channel_keys_set_for_pending_requests_only(nodes):
    channel, peer_key = nodes["node-1"], DHKey().export_public_key()
    keys = channel._channel_keys

    local_key, distant_key = await keys.get_keys("node-2")
    await keys.add_pending_request("node-2", "request-1")
    unexpected = await channel.set_distant_key("node-2", peer_key, "request-2")
    pending = await channel.set_distant_key("node-2", peer_key, "request-1")
    unknown_node = await channel.set_distant_key("node-3", peer_key, "request-1")

    assert distant_key is None
    assert (unexpected, pending, unknown_node) == (False, True, False)
    same_local_key, distant_key = await keys.get_keys("node-2")
    assert same_local_key is local_key
    assert distant_key.export_public_key() == peer_key
    public_key = await channel.get_local_public_key("node-2")
    assert public_key == local_key.export_public_key()


@pytest.mark.asyncio
async def test_channel_local_keys_reloaded_from_database(node_db_path):
    public_key = await _ChannelKeys(node_db_path).get_local_public_key("node-2")

    reloaded = _ChannelKeys(node_db_path)

    assert await reloaded.get_local_public_key("node-2") == public_key
    assert await reloaded.get_local_public_key("node-3") != public_key


@pytest.mark.asyncio
async def test_encrypted_message_round_trip(nodes, grpc_clients):
    """Each node sets up its side of the channel once, then reuses it."""
    for _ in range(2):
        payload, salt, nonce = await nodes["node-1"].format_outgoing_overlay(
            _KEY_REQUEST, "researcher"
        )
        received = await nodes["node-2"].format_incoming_overlay(
            _overlay(payload, salt, nonce, setup=False)
        )

        assert (len(salt), len(nonce)) == (32, 16)
        assert received.to_dict() == _KEY_REQUEST.to_dict()
    assert [grpc.send.call_count for grpc in grpc_clients.values()] == [1, 1]


@pytest.mark.asyncio
async def test_silent_peer_refused(nodes, mocker):
    mocker.patch(f"{_MODULE}.TIMEOUT_NODE_TO_NODE_REQUEST", 0.01)
    message = InnerMessage(node_id="node-1", dest_node_id="node-3")

    with pytest.raises(FedbiomedNodeToNodeError, match="did not answer"):
        await nodes["node-1"].format_outgoing_overlay(message, "researcher")


@pytest.mark.asyncio
async def test_setup_message_round_trip_in_plaintext(nodes, grpc_clients):
    message = ChannelSetupReply(
        node_id="node-1",
        dest_node_id="node-2",
        request_id="request-1",
        public_key=DHKey().export_public_key(),
    )

    payload, salt, nonce = await nodes["node-1"].format_outgoing_overlay(
        message, "researcher", setup=True
    )
    received = await nodes["node-2"].format_incoming_overlay(_overlay(payload))

    assert Serializer.loads(payload) == message.to_dict()
    assert (salt, nonce) == (b"", b"")
    assert received.get_dict() == message.get_dict()
    for grpc in grpc_clients.values():
        grpc.send.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "message, setup, error",
    [
        (Message(), False, "not an inner message"),
        ({"command": "key-request"}, False, "not an inner message"),
        (False, False, "not an inner message"),
        (3, False, "not an inner message"),
        (_KEY_REQUEST, True, "invalid channel setup message type KeyRequest"),
    ],
    ids=["not inner", "dict", "bool", "int", "setup of other message"],
)
async def test_outgoing_overlay_refused(nodes, message, setup, error):
    with pytest.raises(FedbiomedNodeToNodeError, match=error):
        await nodes["node-1"].format_outgoing_overlay(message, "researcher", setup)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "overlay, error",
    [
        (3, "not an overlay message"),
        ([b"4"], "not an overlay message"),
        ({"3": 4}, "not an overlay message"),
        (
            InnerMessage(node_id="node-1", dest_node_id="node-2"),
            "not an overlay message",
        ),
        (_overlay(b"123456123456123456"), "malformed"),
        (_overlay(Serializer.dumps([1, 2])), "not a mapping"),
        (
            _overlay(
                Serializer.dumps(
                    {k: v for k, v in _SETUP_REQUEST.items() if k != "protocol_version"}
                )
            ),
            "KeyError.*protocol_version",
        ),
        (
            _overlay(Serializer.dumps({"node_id": "node-1"})),
            "does not include valid '__type_message__'",
        ),
        (
            _overlay(Serializer.dumps(_KEY_REQUEST.to_dict())),
            "invalid channel setup message type KeyRequest",
        ),
        (
            _overlay(_SETUP_REQUEST_PAYLOAD, b"salt", _NONCE),
            "must not contain encryption parameters",
        ),
        (_overlay(_SETUP_REQUEST_PAYLOAD, node_id="node-3"), "Source node ID"),
        (
            _overlay(_SETUP_REQUEST_PAYLOAD, dest_node_id="node-3"),
            "Destination node ID",
        ),
    ],
    ids=[
        "int",
        "list",
        "dict",
        "inner message",
        "not msgpack",
        "not a dict",
        "missing field",
        "no message type",
        "not a setup message",
        "encryption parameters",
        "other source",
        "other destination",
    ],
)
async def test_plaintext_overlay_refused(nodes, overlay, error):
    with pytest.raises(FedbiomedNodeToNodeError, match=error):
        await nodes["node-2"].format_incoming_overlay(overlay)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload, nonce, error",
    [
        # 0xc1 is never used in MsgPack
        (b"\xc1", _NONCE, "cannot decrypt payload"),
        # ChaCha20 needs a 16-byte nonce
        (b"payload", b"short", "cannot decrypt payload"),
        (Serializer.dumps([1, 2]), _NONCE, "bad inner payload format"),
        (
            Serializer.dumps({"message": _KEY_REQUEST.to_dict()}),
            _NONCE,
            "bad inner payload format",
        ),
        (_signed(DHKey()), _NONCE, "cannot verify payload integrity"),
    ],
    ids=["not msgpack", "bad nonce", "not a dict", "no signature", "other signer"],
)
async def test_encrypted_overlay_refused(nodes, payload, nonce, error):
    """The payload is encrypted with the channel's key; `nonce` is the one sent."""
    salt = b"s" * 32
    _, _, key = await nodes["node-2"]._setup_or_use_channel_keys(
        "node-1", "researcher", salt
    )
    overlay = _overlay(_encrypt(payload, key, _NONCE), salt, nonce, setup=False)

    with pytest.raises(FedbiomedNodeToNodeError, match=error):
        await nodes["node-2"].format_incoming_overlay(overlay)
