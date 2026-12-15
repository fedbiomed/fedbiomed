"""In-process stand-in for the researcher end of the node's gRPC transport.

The node builds its transport as `GrpcController(node_id=..., researchers=...,
on_message=..., on_connection_state=...)`. `FakeResearcher.bind` has that
signature and returns the fake itself, so patching the name the node imports is
the only change made to the node under test.

Messages cross the fake exactly as they cross the real transport: requests are
serialized and handed to `on_message` as dicts on a single transport thread, and
everything the node sends is serialized, decoded and validated again, so a reply
the researcher could not read fails the test.
"""

import queue
import threading
import time
import traceback
from typing import Callable, Dict, List, Optional

from fedbiomed.common.message import FeedbackMessage, Message, OverlayMessage
from fedbiomed.common.serializer import Serializer

# Class name of the acknowledgement the job system sends before a final reply
# (JOB_SYSTEM_PLAN.md, section 4.10). Matched by name: the class may not exist yet.
ACKNOWLEDGEMENT = "JobSubmittedReply"

DEFAULT_TIMEOUT = 10.0


class FakeResearcher:
    """Transport double: delivers requests to the node and records what it sends."""

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._log: List[Message] = []
        self._peers: Dict[str, Callable[[OverlayMessage], None]] = {}
        self._inbox: "queue.Queue[Optional[dict]]" = queue.Queue()
        self._on_message: Optional[Callable[[dict], None]] = None
        self._node_id: Optional[str] = None
        self._errors: List[str] = []
        self._thread = threading.Thread(
            target=self._deliver_loop, name="fbm-test-transport", daemon=True
        )

    # --- what the node sees: the GrpcController interface ---------------------------

    def bind(
        self,
        node_id: str,
        researchers: list,
        on_message: Callable[[dict], None],
        on_connection_state: Optional[Callable] = None,
        debug: bool = False,
    ) -> "FakeResearcher":
        """Stands in for the `GrpcController` constructor.

        Args:
            node_id: ID of the node under test.
            researchers: Researcher credentials, unused.
            on_message: The node's message handler.
            on_connection_state: Connection state recorder, unused.
            debug: Unused.

        Returns:
            This fake, as the node's transport.
        """
        self._node_id = node_id
        self._on_message = on_message
        if not self._thread.is_alive():
            self._thread.start()
        return self

    def start(self, on_finish: Optional[Callable] = None) -> None:
        """Does nothing: there is no connection to open."""

    def is_connected(self) -> bool:
        """The researcher is always reachable."""
        return True

    def send(self, message: Message, broadcast: bool = False) -> None:
        """Records a message sent by the node, as the researcher receives it.

        Args:
            message: Message sent by the node.
            broadcast: Whether the node broadcasts it.

        Raises:
            TypeError: `message` is not a `Message`, which the real transport refuses.
        """
        if not isinstance(message, Message):
            raise TypeError(f"node sent a non-Message object: {type(message)}")

        received = self._as_received(message)
        with self._condition:
            self._log.append(received)
            self._condition.notify_all()

        if isinstance(received, OverlayMessage):
            forward = self._peers.get(received.dest_node_id)
            if forward is not None:
                forward(received)

    # --- what the test sees -------------------------------------------------------

    def get_node_id(self) -> Optional[str]:
        """ID of the node bound to this transport."""
        return self._node_id

    def register_peer(
        self, peer_id: str, on_overlay: Callable[[OverlayMessage], None]
    ) -> None:
        """Relays overlay messages addressed to `peer_id`, as the researcher does.

        Args:
            peer_id: Node ID of the peer.
            on_overlay: Called with each overlay message the node sends to the peer.
        """
        self._peers[peer_id] = on_overlay

    def deliver(self, message: Message) -> None:
        """Sends a message to the node, serialized as on the wire.

        Args:
            message: Request, or overlay message, for the node.
        """
        self.deliver_raw(message.to_dict())

    def deliver_raw(self, payload: dict) -> None:
        """Sends a raw dict to the node, for payloads no valid `Message` produces.

        Args:
            payload: Dict as decoded from the wire.
        """
        self._inbox.put(Serializer.loads(Serializer.dumps(payload)))

    def ask(self, request: Message, timeout: float = DEFAULT_TIMEOUT) -> Message:
        """Sends a request and returns the node's final reply to it.

        Acknowledgements are skipped: the reply is the first other message that
        carries the request's id.

        Args:
            request: Request with a `request_id`.
            timeout: Seconds to wait for the reply.

        Returns:
            The reply.
        """
        self.deliver(request)
        return self.reply_to(request, timeout)

    def reply_to(self, request: Message, timeout: float = DEFAULT_TIMEOUT) -> Message:
        """Waits for the node's final reply to a request already delivered.

        Args:
            request: Request with a `request_id`.
            timeout: Seconds to wait for the reply.

        Returns:
            The reply.
        """
        request_id = request.request_id
        return self.wait_for(
            lambda m: getattr(m, "request_id", None) == request_id
            and type(m).__name__ != ACKNOWLEDGEMENT,
            timeout,
            f"reply to {type(request).__name__} {request_id}",
        )

    def wait_for(
        self,
        predicate: Callable[[Message], bool],
        timeout: float = DEFAULT_TIMEOUT,
        what: str = "message",
    ) -> Message:
        """Waits for the first message sent by the node that matches `predicate`.

        Args:
            predicate: Selects the message.
            timeout: Seconds to wait.
            what: Description of the message, for the failure report.

        Returns:
            The first matching message.

        Raises:
            AssertionError: no such message within `timeout`.
        """
        deadline = time.monotonic() + timeout
        with self._condition:
            while True:
                for message in self._log:
                    if predicate(message):
                        return message
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise AssertionError(
                        f"no {what} within {timeout}s; node sent:\n{self.describe()}"
                    )
                self._condition.wait(remaining)

    def assert_silent(
        self, predicate: Callable[[Message], bool], within: float, what: str
    ) -> None:
        """Checks the node sends no message matching `predicate` for `within` seconds.

        Args:
            predicate: Selects the forbidden message.
            within: Seconds to watch.
            what: Description of the message, for the failure report.

        Raises:
            AssertionError: a matching message was sent.
        """
        try:
            message = self.wait_for(predicate, within, what)
        except AssertionError:
            return
        raise AssertionError(f"unexpected {what}: {message}")

    def messages(self) -> List[Message]:
        """Every message the node sent so far, in order."""
        with self._condition:
            return list(self._log)

    def messages_for(self, request_id: str) -> List[Message]:
        """Final messages the node sent for a request, acknowledgements excluded."""
        return [
            m
            for m in self.messages()
            if getattr(m, "request_id", None) == request_id
            and type(m).__name__ != ACKNOWLEDGEMENT
        ]

    def feedback(self, experiment_id: str) -> List[FeedbackMessage]:
        """Training feedback the node sent for an experiment, in order."""
        return [
            m
            for m in self.messages()
            if isinstance(m, FeedbackMessage)
            and m.scalar is not None
            and m.scalar.experiment_id == experiment_id
        ]

    def get_errors(self) -> List[str]:
        """Exceptions raised by the node's message handler on the transport thread."""
        return list(self._errors)

    def describe(self) -> str:
        """The message log, one line per message, for failure reports."""
        lines = []
        for message in self._log:
            fields = {
                k: v
                for k, v in message.get_dict().items()
                if k in ("request_id", "errnum", "extra_msg", "success", "msg")
            }
            lines.append(f"  {type(message).__name__} {fields}")
        return "\n".join(lines) or "  (nothing)"

    def close(self) -> None:
        """Stops the transport thread."""
        self._inbox.put(None)

    # --- internals ------------------------------------------------------------------

    def _deliver_loop(self) -> None:
        """Calls the node's handler on each incoming message, one at a time."""
        while True:
            payload = self._inbox.get()
            if payload is None:
                return
            try:
                self._on_message(payload)
            except Exception:  # noqa: BLE001 - reported to the test, not swallowed
                self._errors.append(traceback.format_exc())

    @staticmethod
    def _as_received(message: Message) -> Message:
        """The message as the researcher decodes it from the wire."""
        if isinstance(message, FeedbackMessage):
            # Feedback travels as a protobuf message, not as a serialized task
            return FeedbackMessage.from_proto(message.to_proto())
        return Message.from_dict(Serializer.loads(Serializer.dumps(message.to_dict())))
