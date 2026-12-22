import json
import os
import signal
import sys
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import psutil
import pytest
from fedbiomed.common.db import get_database
from fedbiomed.common.exceptions import FedbiomedError
from fedbiomed.node.db_entries import NodeConnectionStateEntry, NodeProcessStateEntry
from fedbiomed.node.node_pm import (
    DEFAULT_NODE_ARGS,
    NodeConnectionStateManager,
    NodeProcessManager,
    _node_signal_trigger_term,
    _start_node_process,
    is_node_running,
)
from fedbiomed.transport.client import (
    Channels,
    ClientStatus,
    ResearcherCredentials,
)
from sqlalchemy import select

State = NodeProcessManager.State
NODE_ID = "node-1"
GUI = {"source": "gui"}


def _ago(delta: timedelta) -> str:
    """The time `delta` ago, in the format the managers store."""
    moment = datetime.now(timezone.utc) - delta
    return moment.replace(microsecond=0).isoformat().replace("+00:00", "Z")


@pytest.fixture
def config(mocker, tmp_path, node_db_path):
    config = mocker.MagicMock()
    config.root = str(tmp_path)
    config.get.side_effect = lambda _section, key: {"id": NODE_ID, "name": "Node 1"}[
        key
    ]
    config.getpath.return_value = node_db_path
    return config


@pytest.fixture
def manager(config):
    return NodeProcessManager(config)


@pytest.fixture
def process_active(mocker):
    """Whether the saved process exists; it does not unless a test says so."""
    return mocker.patch.object(
        NodeProcessManager, "_is_process_active", return_value=False
    )


@pytest.fixture
def popen(mocker):
    return mocker.patch(
        "fedbiomed.node.node_pm.subprocess.Popen",
        return_value=mocker.MagicMock(pid=12345, **{"wait.return_value": 0}),
    )


def _save(node_db_path, **fields):
    """Saves the process state the managers then find."""
    entry = {
        "node_id": NODE_ID,
        "node_name": "Node 1",
        "state": "running",
        "action": "start",
        "pid": 111,
        **fields,
    }
    with get_database(node_db_path).transaction() as session:
        session.add(NodeProcessStateEntry(**entry))


def _saved(node_db_path) -> dict:
    """The saved process state, as is: without the check against the process."""
    with get_database(node_db_path).transaction() as session:
        entry = session.get(NodeProcessStateEntry, NODE_ID)
        return entry.to_dict() if entry else None


def test_running_node_is_found_without_its_database(manager, popen, mocker, tmp_path):
    """Found by the command that `start` runs, and only for its own component."""
    manager.start(node_args={}, background=True)
    arguments = popen.call_args.args[0][1:]
    mocker.stopall()
    # Same arguments, for a process that only waits
    process = psutil.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)", *arguments]
    )
    try:
        assert is_node_running(str(tmp_path))
        assert not is_node_running(str(tmp_path / "other"))
    finally:
        process.kill()
        process.wait()
    assert not is_node_running(str(tmp_path))


# ---------------------------------------------------------------------------
# NodeProcessManager
# ---------------------------------------------------------------------------


def test_new_manager_saves_no_state(manager, node_db_path):
    assert manager.get_status() is State.UNKNOWN
    assert _saved(node_db_path) is None


@pytest.mark.parametrize("background", [True, False], ids=["background", "foreground"])
def test_start_spawns_the_node_and_saves_its_state(
    mocker, manager, config, node_db_path, popen, process_active, background
):
    mocker.patch("fedbiomed.node.node_pm.utc_iso", return_value="now")
    mocker.patch("fedbiomed.node.node_pm.getpass.getuser", return_value="me")
    node_args = {"gpu": False, "gpu_num": 1, "gpu_only": False, "debug": True}
    # Reported running until the foreground wait ends
    process_active.return_value = True
    popen.return_value.wait.side_effect = lambda: setattr(
        process_active, "return_value", False
    )

    manager.start(node_args=node_args, background=background, actor=GUI)

    popen.assert_called_once_with(
        [
            sys.executable,
            "-m",
            "fedbiomed.node.node_pm",
            "--config",
            config.root,
            "--node-args",
            json.dumps(node_args),
        ],
    )
    assert popen.return_value.wait.called is not background
    started = {
        "node_id": NODE_ID,
        "node_name": "Node 1",
        "state": "running",
        "action": "start",
        "pid": 12345,
        "reason": "start_requested",
        "actor": {"source": "gui", "local_username": "me"},
        "updated_at": "now",
        "started_at": "now",
        "node_args": node_args,
        "background": background,
    }
    saved = _saved(node_db_path)
    if background:
        assert saved == started
    else:
        # The foreground start returns once the node exited unasked
        assert (saved["state"], saved["reason"]) == (
            "stopped",
            "status_mismatch_detected",
        )


def test_start_keeps_nothing_of_the_previous_run(
    mocker, manager, node_db_path, popen, process_active
):
    """`merge` copies only the fields `start` sets: any other keeps the previous value."""
    previous = {
        "node_id": NODE_ID,
        "node_name": "Node 1",
        "state": "stopped",
        "action": "stop",
        "pid": 111,
        "reason": "stop_requested",
        "actor": {"source": "previous"},
        "updated_at": "before",
        "started_at": "before",
        "stopped_at": "before",
        "exit_code": -9,
        "node_args": {"gpu": True},
        "background": False,
    }
    # Fails on a new column, to be filled here
    assert set(previous) == set(NodeProcessStateEntry.__table__.columns.keys())
    _save(node_db_path, **previous)
    mocker.patch("fedbiomed.node.node_pm.utc_iso", return_value="now")

    manager.start(node_args={"gpu": False}, background=True)

    saved = _saved(node_db_path)
    kept = {key for key, value in previous.items() if saved.get(key) == value}
    assert kept == {"node_id", "node_name"}


def test_start_is_ignored_while_the_node_runs(
    mocker, manager, node_db_path, popen, process_active
):
    _save(node_db_path)
    process_active.return_value = True
    warning = mocker.patch("fedbiomed.node.node_pm.logger.warning")

    manager.start(node_args={"gpu": False}, actor=GUI)

    warning.assert_called_once_with(
        "Node process is already running. Ignoring start request."
    )
    popen.assert_not_called()
    assert _saved(node_db_path)["pid"] == 111


def test_forced_start_replaces_a_running_node(
    mocker, manager, node_db_path, popen, process_active
):
    _save(node_db_path, started_at="before")
    process_active.return_value = True
    warning = mocker.patch("fedbiomed.node.node_pm.logger.warning")

    manager.start(node_args={"gpu": False}, background=True, force=True)

    warning.assert_called_once_with(
        "Forcing node startup while the database reports it as running. "
        "The previous node process might not have closed properly; "
        "this may cause a process leak."
    )
    saved = _saved(node_db_path)
    assert saved["pid"] == 12345
    assert saved["started_at"] != "before"


def test_start_runs_the_node_when_its_state_cannot_be_saved(
    mocker, manager, popen, process_active
):
    mocker.patch(
        "sqlalchemy.orm.Session.merge", side_effect=FedbiomedError("FB634: locked")
    )
    warning = mocker.patch("fedbiomed.node.node_pm.logger.warning")

    manager.start(node_args={"gpu": False}, background=True)

    popen.assert_called_once()
    warning.assert_called_once_with(
        "Could not persist node process state: FB634: locked"
    )


@pytest.mark.parametrize(
    "wait, exit_code, killed",
    [
        ([0], 0, False),
        ([psutil.TimeoutExpired(seconds=5), -9], -9, True),
        (
            [psutil.TimeoutExpired(seconds=5), psutil.TimeoutExpired(seconds=5)],
            None,
            True,
        ),
    ],
    ids=["terminated", "killed", "survives_kill"],
)
def test_stop_terminates_the_node_and_saves_its_exit(
    mocker, manager, node_db_path, process_active, wait, exit_code, killed
):
    _save(node_db_path, started_at="before")
    process_active.return_value = True
    process = mocker.patch("fedbiomed.node.node_pm.psutil.Process").return_value
    process.wait.side_effect = wait
    record_stop = mocker.spy(manager, "_record_stop")

    manager.stop(actor=GUI, reason="test_stop")

    process.terminate.assert_called_once_with()
    assert process.kill.called is killed
    # Saved as stopping while the process is asked to exit
    assert record_stop.call_args_list[0] == mocker.call(
        State.STOPPING, reason="test_stop", actor=GUI
    )
    saved = _saved(node_db_path)
    assert (saved["state"], saved["action"], saved["reason"]) == (
        "stopped",
        "stop",
        "test_stop",
    )
    assert saved.get("exit_code") == exit_code
    assert saved["actor"]["source"] == "gui"
    assert "stopped_at" in saved
    assert saved["started_at"] == "before"


def test_stop_saves_a_process_that_exited_meanwhile(
    mocker, manager, node_db_path, process_active
):
    _save(node_db_path)
    process_active.return_value = True
    mocker.patch(
        "fedbiomed.node.node_pm.psutil.Process",
        side_effect=psutil.NoSuchProcess(pid=111),
    )

    manager.stop()

    saved = _saved(node_db_path)
    assert (saved["state"], saved["reason"]) == ("stopped", "process_not_found")


@pytest.mark.parametrize(
    "saved_state", [None, "stopping", "stopped"], ids=["unknown", "stopping", "stopped"]
)
def test_stop_is_ignored_unless_the_node_runs(
    mocker, manager, node_db_path, process_active, saved_state
):
    if saved_state:
        _save(node_db_path, state=saved_state)
    process = mocker.patch("fedbiomed.node.node_pm.psutil.Process")
    warning = mocker.patch("fedbiomed.node.node_pm.logger.warning")

    manager.stop()

    warning.assert_called_once_with(
        "Node process is not running. Ignoring stop request."
    )
    process.assert_not_called()


def test_stop_terminates_the_node_when_its_state_cannot_be_saved(
    mocker, manager, node_db_path, process_active
):
    """A database failure is logged, and the node is stopped anyway."""
    _save(node_db_path)
    process_active.return_value = True
    process = mocker.patch("fedbiomed.node.node_pm.psutil.Process").return_value
    process.wait.return_value = 0
    mocker.patch.object(
        manager, "_set_stop_state", side_effect=FedbiomedError("FB634: locked")
    )
    warning = mocker.patch("fedbiomed.node.node_pm.logger.warning")

    manager.stop()

    process.terminate.assert_called_once_with()
    assert warning.call_count == 2


@pytest.mark.parametrize(
    "node_args, background, expected_node_args, expected_background",
    [
        (
            None,
            None,
            {"gpu": True, "gpu_num": 2, "gpu_only": True, "debug": True},
            True,
        ),
        (
            {"gpu_num": 4, "debug": None},
            None,
            {"gpu": True, "gpu_num": 4, "gpu_only": True, "debug": True},
            True,
        ),
        (
            {"gpu": False, "gpu_num": 0, "gpu_only": False, "debug": False},
            False,
            {"gpu": False, "gpu_num": 0, "gpu_only": False, "debug": False},
            False,
        ),
    ],
    ids=["saved", "overridden_in_part", "overridden"],
)
def test_restart_inherits_and_overrides_saved_settings(
    mocker,
    manager,
    node_db_path,
    process_active,
    node_args,
    background,
    expected_node_args,
    expected_background,
):
    _save(
        node_db_path,
        node_args={"gpu": True, "gpu_num": 2, "gpu_only": True, "debug": True},
        background=True,
    )
    stop = mocker.patch.object(manager, "stop")
    start = mocker.patch.object(manager, "start")

    manager.restart(node_args=node_args, background=background, actor=GUI)

    stop.assert_called_once_with(actor=GUI, reason="restart_requested")
    start.assert_called_once_with(
        node_args=expected_node_args,
        background=expected_background,
        actor=GUI,
        reason="restart_requested",
    )


def test_restart_uses_cli_defaults_without_saved_state(mocker, manager):
    mocker.patch.object(manager, "stop")
    start = mocker.patch.object(manager, "start")

    manager.restart(node_args={"gpu_only": True})

    start.assert_called_once_with(
        node_args={**DEFAULT_NODE_ARGS, "gpu_only": True, "gpu": True},
        background=False,
        actor=None,
        reason="restart_requested",
    )


@pytest.mark.parametrize(
    "saved_state, active, status",
    [
        ("running", True, State.RUNNING),
        ("stopping", True, State.STOPPING),
        ("stopped", True, State.STOPPED),
        ("stopping", False, State.STOPPING),
        ("stopped", False, State.STOPPED),
    ],
    ids=[
        "running",
        "stopping",
        "stopped_with_its_pid_reused",
        "stopping_after_exit",
        "stopped",
    ],
)
def test_status_is_the_saved_state(
    manager, node_db_path, process_active, saved_state, active, status
):
    _save(node_db_path, state=saved_state)
    process_active.return_value = active

    assert manager.get_status() is status
    assert _saved(node_db_path)["state"] == saved_state


def test_status_saves_a_running_node_whose_process_is_gone(
    mocker, manager, node_db_path, process_active
):
    """It crashed, was killed, or the machine restarted."""
    _save(node_db_path, exit_code=None)
    mocker.patch("fedbiomed.node.node_pm.utc_iso", return_value="now")

    assert manager.get_status() is State.STOPPED

    saved = _saved(node_db_path)
    assert (saved["action"], saved["reason"], saved["stopped_at"]) == (
        "status_check",
        "status_mismatch_detected",
        "now",
    )
    assert saved["actor"]["source"] == "local"


def test_process_state_is_the_saved_one_outside_any_transaction(
    manager, node_db_path, process_active
):
    _save(node_db_path, state="stopped", actor=GUI, node_args={"gpu": True})

    state = manager.get_process_state()

    assert state.to_dict() == _saved(node_db_path)
    assert (state.state, state.node_args) == ("stopped", {"gpu": True})


def test_process_state_is_unknown_before_a_first_start(manager):
    state = manager.get_process_state()

    assert state.to_dict() == {
        "node_id": NODE_ID,
        "node_name": "Node 1",
        "state": "unknown",
    }


@pytest.mark.parametrize(
    "status, running, active",
    [
        (psutil.STATUS_RUNNING, True, True),
        (psutil.STATUS_SLEEPING, False, False),
        (psutil.STATUS_ZOMBIE, True, False),
    ],
    ids=["running", "ended", "zombie"],
)
def test_process_is_active_while_running_and_not_zombie(
    mocker, manager, status, running, active
):
    process = mocker.patch("fedbiomed.node.node_pm.psutil.Process").return_value
    process.status.return_value = status
    process.is_running.return_value = running

    assert manager._is_process_active(111) is active


def test_process_is_not_active_once_gone(mocker, manager):
    mocker.patch(
        "fedbiomed.node.node_pm.psutil.Process",
        side_effect=psutil.NoSuchProcess(pid=111),
    )

    assert manager._is_process_active(111) is False


@pytest.mark.parametrize(
    "actor, expected",
    [
        (None, {"source": "local", "local_username": "me"}),
        (
            {"source": "gui", "email": "a@b.c", "password": "secret"},
            {"source": "gui", "local_username": "me", "email": "a@b.c"},
        ),
    ],
    ids=["default", "unknown_fields_dropped"],
)
def test_actor_keeps_the_allowed_fields(mocker, actor, expected):
    mocker.patch("fedbiomed.node.node_pm.getpass.getuser", return_value="me")

    assert NodeProcessManager._build_actor(actor) == expected


# ---------------------------------------------------------------------------
# NodeConnectionStateManager
# ---------------------------------------------------------------------------


@pytest.fixture
def connection_manager(config):
    return NodeConnectionStateManager(config)


def _connection_state(**kwargs):
    return {
        "state": ClientStatus.CONNECTED,
        "host": "localhost",
        "port": "50051",
        "mtls": True,
        **kwargs,
    }


def _rows(node_db_path) -> list:
    """The saved connection states, oldest first."""
    with get_database(node_db_path).transaction() as session:
        return [
            entry.to_dict()
            for entry in session.scalars(
                select(NodeConnectionStateEntry).order_by(NodeConnectionStateEntry.id)
            )
        ]


def _save_connection(node_db_path, **fields):
    entry = {
        "node_id": NODE_ID,
        "state": "disconnected",
        "host": "localhost",
        "port": "50051",
        "operation": "researcher_unavailable",
        "reason": "not available",
        "started_at": "2026-08-01T10:00:00Z",
        "updated_at": "2026-08-01T10:00:00Z",
        **fields,
    }
    with get_database(node_db_path).transaction() as session:
        session.add(NodeConnectionStateEntry(**entry))


def _repeat_state(manager, **kwargs):
    """Reports again the state `_save_connection` saves."""
    manager.set_state(
        **_connection_state(
            state=ClientStatus.DISCONNECTED,
            operation="researcher_unavailable",
            reason="not available",
        ),
        **kwargs,
    )


def test_new_connection_manager_saves_no_state(connection_manager, node_db_path):
    assert connection_manager.get_connection_state() is None
    assert connection_manager.get_connection_history() == []
    assert _rows(node_db_path) == []


def test_set_state_saves_the_observed_state(connection_manager):
    connection_manager.set_state(
        **_connection_state(
            researcher_id="researcher-1",
            identity_verified=True,
            operation="researcher_channel_established",
            certificate={"cert_subject": "CN=researcher-1"},
        )
    )

    state = connection_manager.get_connection_state()
    assert (state.id, state.node_id, state.state) == (1, NODE_ID, "connected")
    assert (state.researcher_id, state.identity_verified) == ("researcher-1", True)
    assert state.certificate == {"cert_subject": "CN=researcher-1"}
    assert state.started_at == state.updated_at


def test_each_state_change_is_kept_newest_first(connection_manager):
    for state in (
        ClientStatus.FAILED,
        ClientStatus.DISCONNECTED,
        ClientStatus.CONNECTED,
    ):
        connection_manager.set_state(**_connection_state(state=state))

    history = connection_manager.get_connection_history(limit=2)

    assert [entry.state for entry in history] == ["connected", "disconnected"]
    assert connection_manager.get_connection_state().id == 3


def test_a_change_removes_states_past_retention(connection_manager, node_db_path):
    """A node process may run for months."""
    _save_connection(node_db_path, operation="old", updated_at=_ago(timedelta(days=31)))
    _save_connection(
        node_db_path, operation="recent", updated_at=_ago(timedelta(days=10))
    )

    connection_manager.set_state(**_connection_state(operation="node_starting"))

    assert [row["operation"] for row in _rows(node_db_path)] == [
        "recent",
        "node_starting",
    ]


@pytest.mark.parametrize(
    "age, refresh_interval, refreshed",
    [
        (timedelta(minutes=30), {}, True),
        (timedelta(seconds=30), {}, False),
        (timedelta(minutes=10), {"refresh_interval": timedelta(minutes=30)}, False),
        (timedelta(minutes=31), {"refresh_interval": timedelta(minutes=30)}, True),
    ],
    ids=["stale", "recent", "within_interval", "past_interval"],
)
def test_a_repeated_state_only_refreshes_a_stale_update_time(
    connection_manager, node_db_path, age, refresh_interval, refreshed
):
    """An unreachable researcher is reported again every couple of seconds."""
    updated_at = _ago(age)
    _save_connection(node_db_path, updated_at=updated_at)

    _repeat_state(connection_manager, **refresh_interval)

    [row] = _rows(node_db_path)
    assert (row["updated_at"] != updated_at) is refreshed
    assert row["started_at"] == "2026-08-01T10:00:00Z"


def test_last_error_is_carried_forward(connection_manager, node_db_path):
    _save_connection(
        node_db_path,
        state="failed",
        reason="handshake failed",
        last_error="handshake failed",
        last_error_at="2026-08-01T10:00:00Z",
    )

    connection_manager.set_state(
        **_connection_state(operation="researcher_channel_established")
    )

    state = connection_manager.get_connection_state()
    assert (state.last_error, state.last_error_at) == (
        "handshake failed",
        "2026-08-01T10:00:00Z",
    )
    assert state.reason is None


def test_failure_is_saved_as_last_error(connection_manager):
    connection_manager.set_state(
        **_connection_state(
            state=ClientStatus.FAILED,
            operation="mtls_identity_rejected",
            reason="identity rejected",
        )
    )

    state = connection_manager.get_connection_state()
    assert (state.state, state.last_error) == ("failed", "identity rejected")
    assert state.last_error_at == state.updated_at


def test_set_state_survives_a_database_failure(mocker, connection_manager):
    mocker.patch.object(
        connection_manager._database,
        "transaction",
        side_effect=FedbiomedError("FB634: locked"),
    )
    warning = mocker.patch("fedbiomed.node.node_pm.logger.warning")

    connection_manager.set_state(**_connection_state())

    warning.assert_called_once_with(
        "Could not persist node connection state: FB634: locked"
    )


def test_channel_report_reaches_the_manager(connection_manager):
    """What the transport reports and what the manager records are one contract."""
    channels = Channels(
        researcher=ResearcherCredentials(
            host="localhost", port="50051", certificate=b"researcher-cert"
        ),
        on_connection_state=connection_manager.set_state,
    )
    channels.researcher_id = "researcher-1"

    channels.report_state(
        ClientStatus.FAILED,
        operation="mtls_identity_rejected",
        reason="identity rejected",
        identity_verified=False,
    )

    state = connection_manager.get_connection_state()
    assert (state.state, state.operation) == ("failed", "mtls_identity_rejected")
    assert (state.researcher_id, state.identity_verified) == ("researcher-1", False)
    assert (state.host, state.port) == ("localhost", "50051")


# ---------------------------------------------------------------------------
# Node subprocess
# ---------------------------------------------------------------------------


@pytest.fixture
def node_process(mocker, node_db_path):
    """Mocked `Node` class, on a configuration whose database is in `tmp_path`."""
    config = mocker.patch(
        "fedbiomed.node.node_pm.NodeConfig", autospec=True
    ).return_value
    config.get.return_value = "test-node"
    config.getbool.return_value = False
    config.getpath.return_value = node_db_path
    # Keeps pytest's own Ctrl+C handling; the handlers are kept by signal number
    signal_handlers = {}
    mocker.patch(
        "fedbiomed.node.node_pm.signal.signal", side_effect=signal_handlers.__setitem__
    )
    node_class = mocker.patch("fedbiomed.node.node_pm.Node")
    node_class.return_value.config.getbool.return_value = False
    node_class.return_value._debug = False
    logger = mocker.patch("fedbiomed.node.node_pm.logger")
    return SimpleNamespace(
        config=config,
        node_class=node_class,
        node=node_class.return_value,
        logger=logger,
        signal_handlers=signal_handlers,
    )


def test_start_node_process_records_the_start_then_runs_the_node(node_process):
    _start_node_process("config.ini", {"gpu": False})

    node_process.node.task_manager.assert_called_once()
    # Recorded before the node is built, so the previous run's state is not
    # read as the current one
    state = NodeConnectionStateManager(node_process.config).get_connection_state()
    assert state.operation == "node_starting"


@pytest.mark.parametrize(
    "error",
    [
        FedbiomedError("FB619: no researcher certificate is registered"),
        Exception("oops"),
    ],
    ids=["fedbiomed_error", "unexpected_error"],
)
@pytest.mark.parametrize("step", ["build", "run"])
def test_start_node_process_reports_failures_without_raising(node_process, step, error):
    if step == "build":
        node_process.node_class.side_effect = error
    else:
        node_process.node.task_manager.side_effect = error

    _start_node_process("config.ini", {"gpu": False})

    node_process.logger.critical.assert_called_once_with(f"Node stopped. {error}")


@pytest.mark.parametrize("debug, level", [(True, "DEBUG"), (False, "INFO")])
def test_start_node_process_logs_at_the_node_debug_level(node_process, debug, level):
    node_process.node._debug = debug

    _start_node_process("config.ini", {"gpu": False})

    node_process.logger.setLevel.assert_called_once_with(level)


@pytest.mark.parametrize("approval", [True, False], ids=["approval", "no_approval"])
def test_start_node_process_warns_without_training_plan_approval(
    node_process, approval
):
    # Running without approval is a security risk the operator is warned about
    node_process.node.config.getbool.return_value = approval

    _start_node_process("config.ini", {"gpu": False})

    assert node_process.logger.warning.called is not approval


@pytest.mark.parametrize("connected", [True, False], ids=["connected", "not_connected"])
def test_signal_stops_the_node_and_tells_the_researcher(
    mocker, node_process, connected
):
    mocker.patch("fedbiomed.node.node_pm.time.sleep")
    node_process.node.is_connected.return_value = connected
    _start_node_process("config.ini", {"gpu": False})
    handler = node_process.signal_handlers[signal.SIGTERM]

    with pytest.raises(SystemExit) as exit_info:
        handler(signal.SIGTERM, None)

    assert exit_info.value.code == signal.SIGTERM
    assert node_process.node.send_error.called is connected
    state = NodeConnectionStateManager(node_process.config).get_connection_state()
    assert state.operation == ("node_stopped" if connected else "node_starting")


def test_node_signal_trigger_term_stops_the_current_process(mocker):
    kill = mocker.patch("os.kill")

    _node_signal_trigger_term()

    kill.assert_called_once_with(os.getpid(), signal.SIGTERM)
