"""A scripted remote node, for testing node-to-node traffic without a second node.

The peer encodes and decodes overlay messages with the node's own codec,
`OverlayChannel`, over its own database: the wire format is exercised by an
independent instance of it, as between two real nodes. What the peer answers,
and whether it answers at all, is up to the test.

Channel setup is answered automatically, since every exchange starts with it;
the requests are still recorded for the tests that check them.
"""

import asyncio
import threading
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

from fedbiomed.common.message import (
    ChannelSetupReply,
    ChannelSetupRequest,
    InnerMessage,
    OverlayMessage,
)
from fedbiomed.node.requests._overlay import OverlayChannel

from .requests import RESEARCHER_ID
from .researcher import DEFAULT_TIMEOUT, FakeResearcher

# Answers the peer gives to an inner message from the node: a reply, or None.
Responder = Callable[[InnerMessage], Optional[InnerMessage]]


@dataclass
class Received:
    """An overlay message the node sent to the peer, and its decoded content."""

    overlay: OverlayMessage
    inner: Optional[InnerMessage]
    error: Optional[str] = None


class FakePeer:
    """Remote node `peer_id`, reached through the researcher's relay."""

    def __init__(self, peer_id: str, db: str, researcher: FakeResearcher) -> None:
        """Starts the peer and registers it with the researcher relay.

        Args:
            peer_id: Node ID of the peer.
            db: Database file of the peer, for its channel keys.
            researcher: Relay between the peer and the node under test.
        """
        self._peer_id = peer_id
        self._researcher = researcher
        self._responders: Dict[str, Responder] = {}
        self._received: List[Received] = []
        self._condition = threading.Condition()

        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._loop.run_forever, name=f"fbm-test-peer-{peer_id}", daemon=True
        )
        self._thread.start()
        self._channel: OverlayChannel = self._run(self._make_channel(db))
        researcher.register_peer(peer_id, self._on_overlay)

    async def _make_channel(self, db: str) -> OverlayChannel:
        return OverlayChannel(self._peer_id, db, self)

    def _run(self, coroutine, timeout: float = DEFAULT_TIMEOUT):
        """Runs a coroutine on the peer's loop and returns its result."""
        return asyncio.run_coroutine_threadsafe(coroutine, self._loop).result(timeout)

    # --- transport used by the peer's OverlayChannel --------------------------------

    def send(self, message: OverlayMessage, broadcast: bool = False) -> None:
        """Relays a message from the peer to the node, through the researcher."""
        self._researcher.deliver(message)

    # --- what the test scripts ------------------------------------------------------

    def get_peer_id(self) -> str:
        """Node ID of the peer."""
        return self._peer_id

    def on(self, message_type: type, responder: Responder) -> None:
        """Answers each inner message of `message_type` the node sends.

        Args:
            message_type: Inner message class.
            responder: Builds the answer, or returns None to stay silent.
        """
        self._responders[message_type.__name__] = responder

    def send_inner(self, message: InnerMessage, setup: bool = False) -> None:
        """Sends an inner message to the node, encrypted unless `setup`.

        Encrypting a first message makes the peer's codec ask the node for its
        channel key, as a real node does.

        Args:
            message: Inner message, from this peer to the node.
            setup: Send it as a plaintext channel setup message.
        """
        self._run(self._send_inner(message, setup), timeout=2 * DEFAULT_TIMEOUT)

    def overlay_for(self, message: InnerMessage, setup: bool = False) -> OverlayMessage:
        """Builds the overlay message carrying `message`, without sending it."""
        return self._run(self._overlay_for(message, setup), timeout=2 * DEFAULT_TIMEOUT)

    def received(
        self, message_type: type, timeout: float = DEFAULT_TIMEOUT
    ) -> Received:
        """Waits for the first message of `message_type` the node sent to the peer."""
        return self.wait_for(
            lambda r: r.inner is not None and isinstance(r.inner, message_type),
            timeout,
            message_type.__name__,
        )

    def all_received(self) -> List[Received]:
        """Everything the node sent to the peer, in order."""
        with self._condition:
            return list(self._received)

    def close(self) -> None:
        """Stops the peer's loop."""
        self._loop.call_soon_threadsafe(self._loop.stop)

    # --- internals ------------------------------------------------------------------

    def wait_for(self, predicate, timeout: float, what: str) -> Received:
        """Waits for the first message the node sent to the peer matching `predicate`."""
        deadline = time.monotonic() + timeout
        with self._condition:
            while True:
                for item in self._received:
                    if predicate(item):
                        return item
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    seen = [
                        type(r.inner).__name__ if r.inner else r.error
                        for r in self._received
                    ]
                    raise AssertionError(
                        f"peer received no {what} within {timeout}s; received {seen}"
                    )
                self._condition.wait(remaining)

    async def _overlay_for(self, message: InnerMessage, setup: bool) -> OverlayMessage:
        overlay, salt, nonce = await self._channel.format_outgoing_overlay(
            message, RESEARCHER_ID, setup
        )
        return OverlayMessage(
            researcher_id=RESEARCHER_ID,
            node_id=self._peer_id,
            dest_node_id=message.dest_node_id,
            overlay=overlay,
            setup=setup,
            salt=salt,
            nonce=nonce,
        )

    async def _send_inner(self, message: InnerMessage, setup: bool) -> None:
        self.send(await self._overlay_for(message, setup))

    def _on_overlay(self, overlay: OverlayMessage) -> None:
        """Called by the relay, on the node's thread: hands over to the peer's loop."""
        asyncio.run_coroutine_threadsafe(self._handle(overlay), self._loop)

    async def _handle(self, overlay: OverlayMessage) -> None:
        try:
            inner = await self._channel.format_incoming_overlay(overlay)
        except Exception as exp:  # noqa: BLE001 - recorded for the test to see
            self._record(Received(overlay, None, repr(exp)))
            return
        self._record(Received(overlay, inner))

        if isinstance(inner, ChannelSetupRequest):
            await self._send_inner(
                ChannelSetupReply(
                    request_id=inner.request_id,
                    node_id=self._peer_id,
                    dest_node_id=inner.node_id,
                    public_key=await self._channel.get_local_public_key(inner.node_id),
                ),
                setup=True,
            )
        elif isinstance(inner, ChannelSetupReply):
            await self._channel.set_distant_key(
                inner.node_id, inner.public_key, inner.request_id
            )
        else:
            responder = self._responders.get(type(inner).__name__)
            answer = responder(inner) if responder else None
            if answer is not None:
                # Encrypting may wait for a channel setup answered on this loop:
                # do not block the handler while it does.
                asyncio.ensure_future(self._send_inner(answer, setup=False))

    def _record(self, item: Received) -> None:
        with self._condition:
            self._received.append(item)
            self._condition.notify_all()
