# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

"""Node process lifecycle manager."""

import enum
import getpass
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from types import FrameType
from typing import Any, Dict, List, Optional, Union

import psutil
from sqlalchemy import delete, select

from fedbiomed.common.constants import ErrorNumbers
from fedbiomed.common.db import get_database, utc_iso
from fedbiomed.common.exceptions import FedbiomedError
from fedbiomed.common.logger import DEFAULT_APPLICATION_LOG_FILE, logger
from fedbiomed.node.config import NodeConfig
from fedbiomed.node.db_entries import NodeConnectionStateEntry, NodeProcessStateEntry
from fedbiomed.node.node import Node
from fedbiomed.transport.client import ClientStatus

DEFAULT_NODE_ARGS = {
    "gpu": False,
    "gpu_num": 1,
    "gpu_only": False,
    "debug": False,
}


def is_node_running(root: str) -> bool:
    """Whether a process on this machine runs the node of the component at `root`.

    Does not read the database, which may not be usable yet.
    """
    for process in psutil.process_iter(["cmdline"]):
        # None when the process of another user can not be read
        arguments = process.info["cmdline"] or []
        # As started by `NodeProcessManager.start`
        if "fedbiomed.node.node_pm" in arguments and "--config" in arguments:
            config_root = arguments[arguments.index("--config") + 1]
            if os.path.realpath(config_root) == os.path.realpath(root):
                return True
    return False


def _node_signal_trigger_term() -> None:
    """Triggers a TERM signal to the current process."""
    os.kill(os.getpid(), signal.SIGTERM)


def _start_node_process(config_path: str, node_args: Union[str, dict]) -> None:
    """Start the node runtime inside the managed subprocess.

    Args:
        config_path: Path to the node configuration directory.
        node_args: Arguments for the node.
    """
    config = NodeConfig(root=config_path)
    node_args = json.loads(node_args) if isinstance(node_args, str) else node_args
    connection_state = NodeConnectionStateManager(config)

    # Built inside the try below: building it can fail on a bad configuration.
    _node: Optional[Node] = None

    def _node_signal_handler(signum: int, frame: Union[FrameType, None]):
        """Signal handler that terminates the process.

        Args:
            signum: Signal number received.
            frame: Frame object received. Currently unused

        Raises:
           SystemExit: Always raised.
        """
        try:
            if _node and _node.is_connected():
                logger.security_event(
                    operation="node_stopped",
                    status="success",
                    researcher_id=None,
                    node_name=_node.node_name,
                    reason="signal_received",
                    signal_number=signum,
                )
                connection_state.set_state(
                    state=ClientStatus.DISCONNECTED,
                    host=config.get("researcher", "ip"),
                    port=config.get("researcher", "port"),
                    mtls=config.getbool(
                        "authentication", "mutual_authentication", fallback="False"
                    ),
                    operation="node_stopped",
                    reason="signal_received",
                )

                _node.send_error(
                    ErrorNumbers.FB312, extra_msg="Node is stopped", broadcast=True
                )
                time.sleep(2)
                logger.critical(
                    "Node stopped in signal_handler, probably node exit on error or user decision (Ctrl C)"
                )
            else:
                logger.info(
                    "Cannot send error message to researcher (node not initialized yet)"
                )
                logger.info(
                    "Node stopped in signal_handler, probably node exit on error or user decision (Ctrl C)"
                )
        finally:
            time.sleep(0.5)
            sys.exit(signum)

    # Recorded before the node is built, so that the state of the previous run is
    # not read as the current one while this one starts.
    connection_state.set_state(
        state=ClientStatus.DISCONNECTED,
        host=config.get("researcher", "ip"),
        port=config.get("researcher", "port"),
        mtls=config.getbool(
            "authentication", "mutual_authentication", fallback="False"
        ),
        operation="node_starting",
        reason="Node starting, connecting to the researcher.",
    )

    try:
        _node = Node(config, node_args, on_connection_state=connection_state.set_state)

        logger.info(str(_node))
        logger.info(f"Node name: {_node.config.get('default', 'name')}")

        if getattr(_node, "_debug", False):
            logger.setLevel("DEBUG")
        else:
            logger.setLevel("INFO")

        signal.signal(signal.SIGTERM, _node_signal_handler)
        signal.signal(signal.SIGINT, _node_signal_handler)
        logger.info("Launching node...")

        if not _node.config.getbool("security", "training_plan_approval"):
            logger.warning(
                "Training plan approval for train request is not activated. "
                + "This might cause security problems. Please, consider to enable training plan approval."
            )

        logger.info("Starting communication channel with network")

        _node.start_messaging(_node_signal_trigger_term)
        logger.info("Starting node to node router")
        _node.start_protocol()
        logger.info("Starting task manager")
        _node.task_manager()

    except FedbiomedError as exp:
        logger.security_event(
            operation="node_stopped",
            status="error",
            researcher_id=None,
            node_name=_node.node_name if _node else None,
            reason="fedbiomed_error",
            error_message=str(exp),
        )
        logger.critical(f"Node stopped. {exp}")

    except Exception as exp:
        logger.security_event(
            operation="node_stopped",
            status="error",
            researcher_id=None,
            node_name=_node.node_name if _node else None,
            reason="unexpected_exception",
            error_message=str(exp),
            exception_type=type(exp).__name__,
        )
        if _node:
            _node.send_error(ErrorNumbers.FB300, extra_msg="Error = " + str(exp))
        logger.critical(f"Node stopped. {exp}")


class NodeProcessManager:
    """Manages the node subprocess of a configuration, and its state in the node database."""

    # Tables this manager owns; the only ones it reads or writes
    MODELS = (NodeProcessStateEntry,)

    class State(enum.Enum):
        """State of the node process."""

        RUNNING = "running"
        STOPPING = "stopping"
        STOPPED = "stopped"
        UNKNOWN = "unknown"  # no state saved: the node was never started

    def __init__(self, config: NodeConfig) -> None:
        """Initialize with the node's database.

        Args:
            config: Configuration of the node to spawn and manage.
        """
        self._config = config
        self._node_id = config.get("default", "id")
        self._node_name = config.get("default", "name")
        self._database = get_database(config.getpath("default", "db"))

    @staticmethod
    def _build_actor(actor: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Build a sanitized actor dictionary for process state attribution.

        Args:
            actor: Dictionary containing actor information. If None, it will generate a default actor with local source and username.
        Returns:
            A sanitized dictionary with allowed actor fields and defaults.
        """
        base = {
            "source": "local",
            "local_username": getpass.getuser(),
        }
        if not actor:
            return base

        allowed = {
            "source",
            "user_id",
            "email",
            "role",
            "name",
            "surname",
            "local_username",
        }
        base.update({key: value for key, value in actor.items() if key in allowed})
        return base

    def _record_start(
        self,
        *,
        pid: int,
        node_args: Dict[str, Any],
        background: bool,
        actor: Optional[Dict[str, Any]],
        reason: Optional[str],
    ) -> None:
        """Saves the state of a process just started, in place of the previous one.

        A database failure is logged, not raised: the process runs anyway.

        Args:
            pid: PID of the started process.
            node_args: Arguments the process was started with.
            background: Whether the process runs in the background.
            actor: Optional user/source metadata for process state attribution.
            reason: Optional reason for starting the process.
        """
        now = utc_iso()
        try:
            with self._database.transaction() as session:
                session.merge(
                    NodeProcessStateEntry(
                        node_id=self._node_id,
                        node_name=self._node_name,
                        state=self.State.RUNNING.value,
                        action="start",
                        pid=pid,
                        reason=reason,
                        actor=self._build_actor(actor),
                        updated_at=now,
                        started_at=now,
                        # `merge` replaces only the fields given, even as None
                        stopped_at=None,
                        exit_code=None,
                        node_args=node_args,
                        background=background,
                    )
                )
        except Exception as e:
            logger.warning(f"Could not persist node process state: {e}")

    def _set_stop_state(
        self,
        entry: NodeProcessStateEntry,
        *,
        state: State,
        action: str,
        reason: Optional[str],
        actor: Optional[Dict[str, Any]] = None,
        exit_code: Optional[int] = None,
    ) -> None:
        """Sets a stopping or stopped state on the saved `entry`.

        Args:
            entry: Saved process state, in an open transaction.
            state: `STOPPING` or `STOPPED`.
            action: The action that triggered the state change.
            reason: Optional reason for the state change.
            actor: Optional user/source metadata for process state attribution.
            exit_code: Optional exit code of the process.
        """
        now = utc_iso()
        entry.state = state.value
        entry.action = action
        entry.reason = reason
        entry.actor = self._build_actor(actor)
        entry.exit_code = exit_code
        entry.updated_at = now
        if state is self.State.STOPPED:
            entry.stopped_at = now

    def _record_stop(
        self,
        state: State,
        reason: Optional[str],
        actor: Optional[Dict[str, Any]] = None,
        exit_code: Optional[int] = None,
    ) -> None:
        """Saves a state of `stop`; a database failure is logged, not raised.

        Args:
            state: `STOPPING` or `STOPPED`.
            reason: Optional reason for the state change.
            actor: Optional user/source metadata for process state attribution.
            exit_code: Optional exit code of the process.
        """
        try:
            with self._database.transaction() as session:
                self._set_stop_state(
                    session.get(NodeProcessStateEntry, self._node_id),
                    state=state,
                    action="stop",
                    reason=reason,
                    actor=actor,
                    exit_code=exit_code,
                )
        except Exception as e:
            logger.warning(f"Could not persist node process state: {e}")

    def start(
        self,
        node_args: dict,
        background: bool = False,
        actor: Optional[Dict[str, Any]] = None,
        reason: Optional[str] = "start_requested",
        force: bool = False,
    ) -> None:
        """Spawn a node subprocess.

        Args:
            node_args: Dict of arguments forwarded to the node subprocess.
            background: If True, the node will be started in the background.
            actor: Optional user/source metadata for process state attribution.
            reason: Optional reason for starting the process, default is "start_requested".
            force: Start a new process and replace its database state even when
                the node is currently reported as running.
        """

        status = self.get_status()
        if status is self.State.RUNNING and not force:
            logger.warning("Node process is already running. Ignoring start request.")
            return
        if status is self.State.RUNNING:
            logger.warning(
                "Forcing node startup while the database reports it as running. "
                "The previous node process might not have closed properly; "
                "this may cause a process leak."
            )

        logger.info(f"Starting node subprocess with python={sys.executable}")
        logger.info(f"Node subprocess config root={self._config.root}")
        logger.info(
            "Application logs will be logged to file: "
            f"{os.path.join(self._config.root, 'log', DEFAULT_APPLICATION_LOG_FILE)}"
        )
        # We are starting a new node process. We generate a new pid after starting the process.
        _process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "fedbiomed.node.node_pm",
                "--config",
                self._config.root,
                "--node-args",
                json.dumps(
                    node_args
                ),  # Convert to string to pass using subprocess (will be parsed back to dict in the subprocess)
            ],
        )

        self._record_start(
            pid=_process.pid,
            node_args=node_args,
            background=background,
            actor=actor,
            reason=reason,
        )
        logger.info(f"Node '{self._node_id}' started (pid={_process.pid}).")

        if not background:
            exit_code = _process.wait()
            # Records the exit when it was not requested from the GUI or the CLI
            self.get_status()
            logger.info(
                f"Node process pid={_process.pid} exited with code {exit_code}."
            )

    def stop(
        self,
        actor: Optional[Dict[str, Any]] = None,
        reason: Optional[str] = "stop_requested",
    ) -> None:
        """Terminate the running node subprocess.

        Args:
            actor: Optional user/source metadata for process state attribution.
            reason: Optional reason for stopping the process, default is "stop_requested".
        """
        process_state = self.get_process_state()
        if process_state.state != self.State.RUNNING.value:
            logger.warning("Node process is not running. Ignoring stop request.")
            return

        pid = process_state.pid
        self._record_stop(self.State.STOPPING, reason=reason, actor=actor)

        try:
            _process = psutil.Process(pid)
        except psutil.NoSuchProcess:
            # Exited since the state was read
            logger.warning(
                f"Node process pid={pid} does not exist. Updating the database accurately."
            )
            self._record_stop(
                self.State.STOPPED, reason="process_not_found", actor=actor
            )
            return

        _process.terminate()
        logger.info(f"Sent termination signal to node process (pid={_process.pid}).")

        exit_code = None
        try:
            exit_code = _process.wait(timeout=5)
        except psutil.TimeoutExpired:
            logger.warning(
                f"Federated Node Process did not terminate; sending SIGKILL to (pid={_process.pid})."
            )
            _process.kill()
            try:
                exit_code = _process.wait(timeout=5)
            except psutil.TimeoutExpired:
                logger.error(
                    f"Node process (pid={_process.pid}) did not terminate after SIGKILL. "
                    "Potential process leak - manual intervention required."
                )

        self._record_stop(
            self.State.STOPPED, reason=reason, actor=actor, exit_code=exit_code
        )
        logger.info("Node process stopped.")

    def restart(
        self,
        node_args: Optional[Dict[str, Any]] = None,
        background: Optional[bool] = None,
        actor: Optional[Dict[str, Any]] = None,
        reason: Optional[str] = "restart_requested",
    ) -> None:
        """Stop then start the node subprocess.

        Args:
            node_args: Partial arguments to override the last saved execution
                settings. Omitted values inherit saved settings.
            background: Whether to start the node in the background. If omitted,
                the last saved execution mode is used.
            actor: Optional user/source metadata for process state attribution.
            reason: Optional reason for restarting the process, default is "restart_requested".
        """
        saved = self.get_process_state()
        effective_node_args = {**DEFAULT_NODE_ARGS, **(saved.node_args or {})}
        if node_args:
            effective_node_args.update(
                {key: value for key, value in node_args.items() if value is not None}
            )
        if effective_node_args["gpu_only"]:
            effective_node_args["gpu"] = True
        if background is None:
            background = bool(saved.background)

        self.stop(actor=actor, reason=reason)
        self.start(
            node_args=effective_node_args,
            background=background,
            actor=actor,
            reason=reason,
        )

    def _is_process_active(self, pid: int) -> bool:
        """Check if a process with the given PID is active and running."""
        try:
            process = psutil.Process(pid)
            if process.status() == psutil.STATUS_ZOMBIE:
                return False
            return process.is_running()
        except psutil.NoSuchProcess:
            return False

    def get_status(self) -> State:
        """Get the current status of the node subprocess, as `get_process_state` checks it."""
        return self.State(self.get_process_state().state)

    def get_process_state(self) -> NodeProcessStateEntry:
        """Get the saved node process state, after checking it against the process.

        A process saved as running that no longer exists - it crashed, was killed, or
        the machine restarted - is saved as stopped.

        Returns:
            The saved state, or a state `unknown` when the node was never started.
        """
        with self._database.transaction() as session:
            entry = session.get(NodeProcessStateEntry, self._node_id)
            if entry is None:
                return NodeProcessStateEntry(
                    node_id=self._node_id,
                    node_name=self._node_name,
                    state=self.State.UNKNOWN.value,
                    action=None,
                    pid=None,
                )

            if entry.state == self.State.RUNNING.value and not self._is_process_active(
                entry.pid
            ):
                logger.warning(
                    f"Node process pid={entry.pid} is saved as running but does not "
                    "exist. Updating database to STOPPED."
                )
                self._set_stop_state(
                    entry,
                    state=self.State.STOPPED,
                    action="status_check",
                    reason="status_mismatch_detected",
                )

            # A copy: the entry's attributes expire when the transaction ends
            return NodeProcessStateEntry.from_dict(entry.to_dict())


class NodeConnectionStateManager:
    """Records what the node observes on its channel to the researcher.

    The node process writes here as its connection state changes, so that another
    process - typically the GUI - reads the last known state without parsing logs.
    """

    # Tables this manager owns; the only ones it reads or writes
    MODELS = (NodeConnectionStateEntry,)

    def __init__(self, config: NodeConfig) -> None:
        """Initialize with the node's database.

        Args:
            config: Node configuration object providing the node id and database.
        """
        self._node_id = config.get("default", "id")
        self._database = get_database(config.getpath("default", "db"))

    def set_state(
        self,
        *,
        state: ClientStatus,
        host: str,
        port: str,
        mtls: bool,
        researcher_id: Optional[str] = None,
        identity_verified: Optional[bool] = None,
        operation: Optional[str] = None,
        reason: Optional[str] = None,
        certificate: Optional[Dict[str, str]] = None,
        refresh_interval: timedelta = timedelta(minutes=5),
    ) -> None:
        """Persist the connection state the node just observed.

        Each change adds a row, and rows older than 30 days are removed. A state
        repeating itself adds no row and refreshes `updated_at` at most every
        `refresh_interval`: an unreachable researcher is retried every couple of seconds.

        Args:
            state: Status of the channel, as the transport reports it.
            host: Researcher host the node connects to.
            port: Researcher port the node connects to.
            mtls: Whether mutual TLS is enabled on this node.
            researcher_id: Id of the researcher, once known.
            identity_verified: Whether the researcher accepted this node's identity.
            operation: Name of the underlying event, as recorded in the security audit.
            reason: Readable detail, typically the error message.
            certificate: Audit fields of the peer certificate.
            refresh_interval: Minimum delay between two refreshes of `updated_at`
                while the state repeats itself.
        """
        now = utc_iso()
        try:
            with self._database.transaction() as session:
                latest = session.scalars(
                    select(NodeConnectionStateEntry)
                    .order_by(NodeConnectionStateEntry.id.desc())
                    .limit(1)
                ).first()

                if latest is not None and (
                    latest.state,
                    latest.operation,
                    latest.reason,
                ) == (state.name.lower(), operation, reason):
                    # Same instant format throughout, so the strings compare as the
                    # instants do. A refresh interval keeps "last observed" meaningful
                    # while a researcher down for a day costs a few writes an hour, not
                    # one every retry.
                    if latest.updated_at < utc_iso(
                        datetime.now(timezone.utc) - refresh_interval
                    ):
                        latest.updated_at = now
                    return

                last_error = latest.last_error if latest else None
                last_error_at = latest.last_error_at if latest else None
                if state is ClientStatus.FAILED:
                    last_error, last_error_at = reason, now

                session.add(
                    NodeConnectionStateEntry(
                        node_id=self._node_id,
                        state=state.name.lower(),
                        host=host,
                        port=port,
                        researcher_id=researcher_id,
                        mtls=mtls,
                        identity_verified=identity_verified,
                        operation=operation,
                        reason=reason,
                        certificate=certificate,
                        started_at=now,
                        updated_at=now,
                        last_error=last_error,
                        last_error_at=last_error_at,
                    )
                )
                session.execute(
                    delete(NodeConnectionStateEntry).where(
                        NodeConnectionStateEntry.updated_at
                        < utc_iso(datetime.now(timezone.utc) - timedelta(days=30))
                    )
                )
        except Exception as e:
            logger.warning(f"Could not persist node connection state: {e}")

    def get_connection_state(self) -> Optional[NodeConnectionStateEntry]:
        """Get the last known connection state, or None when none was recorded yet."""
        history = self.get_connection_history(limit=1)
        return history[0] if history else None

    def get_connection_history(self, limit: int = 20) -> List[NodeConnectionStateEntry]:
        """Get the latest connection state changes, newest first.

        Args:
            limit: Maximum number of entries to return.
        """
        with self._database.transaction() as session:
            entries = session.scalars(
                select(NodeConnectionStateEntry)
                .order_by(NodeConnectionStateEntry.id.desc())
                .limit(limit)
            ).all()
            # Detached as loaded: the attributes of entries in the session expire
            # when the transaction ends
            session.expunge_all()
        return entries


if __name__ == "__main__":
    """Entry point for the node subprocess when started by the NodeProcessManager.

    This function is called with the node configuration and arguments, and it starts the node runtime.
    """
    import argparse

    parser = argparse.ArgumentParser(description="Fed-BioMed Node Process Manager")
    parser.add_argument(
        "--config", type=str, required=True, help="Path to node configuration directory"
    )
    parser.add_argument(
        "--node-args", type=str, required=False, help="JSON string of node arguments"
    )

    args = parser.parse_args()
    _start_node_process(args.config, args.node_args)
