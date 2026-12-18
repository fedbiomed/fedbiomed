"""Gates a training plan waits on, so a test controls when a training proceeds.

The node imports the training plan source in the test process, so the plan and
the test share this module: a plan given `model_args={"gate": key}` blocks in
`training_step` until the test opens that key's gate.
"""

import threading
import uuid
from typing import Dict

_lock = threading.Lock()
_gates: Dict[str, threading.Event] = {}
_entered: Dict[str, threading.Event] = {}

# Longest a gated training waits: a test that never opens its gate fails the
# training instead of blocking the node forever.
MAX_WAIT = 60.0


def _get(registry: Dict[str, threading.Event], key: str) -> threading.Event:
    with _lock:
        return registry.setdefault(key, threading.Event())


def new_gate() -> str:
    """Creates a closed gate and returns its key."""
    key = f"gate-{uuid.uuid4()}"
    _get(_gates, key)
    _get(_entered, key)
    return key


def wait(key: str) -> None:
    """Signal that training started and wait for the test to open the gate.

    Raises:
        TimeoutError: The gate remained closed for the entire wait.
    """
    _get(_entered, key).set()
    if not _get(_gates, key).wait(MAX_WAIT):
        raise TimeoutError(f"Training gate {key} did not open within {MAX_WAIT}s")


def wait_entered(key: str, timeout: float) -> bool:
    """Waits until a training reached its gate; True if it did."""
    return _get(_entered, key).wait(timeout)


def has_entered(key: str) -> bool:
    """Whether a training reached its gate."""
    return _get(_entered, key).is_set()


def open_gate(key: str) -> None:
    """Lets the training waiting on `key` proceed."""
    _get(_gates, key).set()


def open_all() -> None:
    """Opens every gate, so no training stays blocked after a test."""
    with _lock:
        gates = list(_gates.values())
    for gate in gates:
        gate.set()
