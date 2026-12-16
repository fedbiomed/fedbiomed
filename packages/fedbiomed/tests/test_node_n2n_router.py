import asyncio
import time
from unittest.mock import AsyncMock, MagicMock, call

import pytest
from fedbiomed.common.message import InnerMessage, KeyReply, OverlayMessage
from fedbiomed.common.synchro import EventWaitExchange
from fedbiomed.node.requests._n2n_router import NodeToNodeRouter, _NodeToNodeAsyncRouter
from fedbiomed.transport.controller import GrpcController

_MODULE = "fedbiomed.node.requests._n2n_router"
_NODE_ID = "test-node-id"


class _Stop(Exception):
    """Ends a loop the test drives."""


def _overlay_message(dest_node_id=_NODE_ID):
    return OverlayMessage(
        node_id="n1",
        dest_node_id=dest_node_id,
        overlay=b"content",
        researcher_id="r1",
        setup=False,
        salt=b"salt",
        nonce=b"nonce",
    )


def _router(router_class, db_path):
    return router_class(
        _NODE_ID,
        db_path,
        MagicMock(spec=GrpcController),
        MagicMock(spec=EventWaitExchange),
        MagicMock(spec=EventWaitExchange),
    )


def _wait_until(condition):
    deadline = time.time() + 2
    while not condition():
        assert time.time() < deadline, "router thread did not answer"
        time.sleep(0.01)


async def _await_until(condition):
    deadline = time.time() + 2
    while not condition():
        assert time.time() < deadline, "router did not answer"
        await asyncio.sleep(0.01)


@pytest.fixture
def channel(mocker):
    """Overlay channel, which decrypts the message into a key reply."""
    channel = mocker.patch(f"{_MODULE}.OverlayChannel", autospec=True).return_value
    channel.format_incoming_overlay.return_value = KeyReply(
        dest_node_id=_NODE_ID, node_id="n1", public_key=b"k", secagg_id="s"
    )
    return channel


@pytest.fixture
def controller(mocker):
    """Message handler, which returns the arguments of its final step."""
    controller = mocker.patch(
        f"{_MODULE}.NodeToNodeController", autospec=True
    ).return_value
    controller.handle.return_value = {"key": "value"}
    return controller


@pytest.fixture
def async_router(channel, controller, node_db_path):
    return _router(_NodeToNodeAsyncRouter, node_db_path)


@pytest.mark.asyncio
async def test_submitted_message_is_processed_then_forgotten(async_router, controller):
    run = asyncio.create_task(async_router._run_async())
    try:
        await async_router._submit(_overlay_message())
        await _await_until(lambda: controller.final.await_count)
        await _await_until(lambda: not async_router._active_tasks)

        assert not async_router._task_clean_active_tasks.done()
        controller.final.assert_awaited_once_with("KeyReply", key="value")
    finally:
        run.cancel()
        async_router._task_clean_active_tasks.cancel()
        await asyncio.gather(
            run, async_router._task_clean_active_tasks, return_exceptions=True
        )


@pytest.mark.asyncio
async def test_full_queue_drops_the_message(channel, controller, node_db_path, mocker):
    mocker.patch(f"{_MODULE}.MAX_N2N_ROUTER_QUEUE_SIZE", 1)
    async_router = _router(_NodeToNodeAsyncRouter, node_db_path)

    await async_router._submit("first")
    await async_router._submit("second")

    assert async_router._queue.qsize() == 1
    assert async_router._queue.get_nowait() == "first"


@pytest.mark.asyncio
async def test_finished_task_leaves_the_active_tasks(async_router):
    """A task unknown to the router is ignored."""
    known, other, unknown = (asyncio.create_task(asyncio.sleep(0)) for _ in range(3))
    for task in (known, other):
        async_router._active_tasks[task.get_name()] = {
            "start_time": time.time(),
            "task": task,
            "finally": False,
        }

    await asyncio.gather(known, other, unknown)

    async_router._remove_finished_task(known)
    async_router._remove_finished_task(unknown)
    await _await_until(lambda: len(async_router._active_tasks) == 1)

    assert list(async_router._active_tasks) == [other.get_name()]


@pytest.mark.asyncio
async def test_timed_out_task_is_cancelled_once(async_router, mocker):
    mocker.patch(f"{_MODULE}.OVERLAY_MESSAGE_PROCESS_TIMEOUT", 0.5)
    # Two cleaning passes, then the loop ends
    aio = mocker.patch(f"{_MODULE}.asyncio", wraps=asyncio)
    aio.sleep = AsyncMock(side_effect=[None, None, _Stop])
    recent, late = MagicMock(), MagicMock()
    now = time.time()
    async_router._active_tasks.update(
        {
            "recent": {"start_time": now, "task": recent, "finally": False},
            "late": {"start_time": now - 1, "task": late, "finally": False},
        }
    )

    with pytest.raises(_Stop):
        await async_router._clean_active_tasks()

    late.cancel.assert_called_once()
    recent.cancel.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "dest_node_id, handler, handled, final_calls",
    [
        (_NODE_ID, {}, True, [call("KeyReply", key="value")]),
        (_NODE_ID, {"return_value": None}, True, [call("KeyReply")]),
        ("other-node", {}, False, []),
        (_NODE_ID, {"side_effect": asyncio.CancelledError}, True, []),
        (_NODE_ID, {"side_effect": _Stop}, True, []),
    ],
    ids=[
        "processed",
        "handler returns nothing",
        "sent to another node",
        "cancelled",
        "handler failed",
    ],
)
async def test_overlay_message_process(
    async_router, channel, controller, dest_node_id, handler, handled, final_calls
):
    """Errors are logged, not raised."""
    controller.handle.configure_mock(**handler)
    async_router._active_tasks[asyncio.current_task().get_name()] = {}

    await async_router._overlay_message_process(_overlay_message(dest_node_id))

    assert channel.format_incoming_overlay.called is handled
    assert controller.handle.called is handled
    assert controller.final.await_args_list == final_calls


def test_router_works_on_its_own_thread(channel, controller, node_db_path):
    """The thread is a daemon: it stays idle after the test, as on a node.

    Its task cleaning loop is cancelled, so it no longer calls `asyncio.sleep`, which
    other tests patch.
    """
    channel.format_outgoing_overlay.return_value = (b"overlay", b"salt", b"nonce")
    inner = InnerMessage(node_id="n1", dest_node_id="n2")
    router = _router(NodeToNodeRouter, node_db_path)

    router.start()
    try:
        _wait_until(lambda: router._loop is not None)
        router.submit(_overlay_message())
        outgoing = router.format_outgoing_overlay(inner, "r1")
        _wait_until(lambda: controller.final.await_count)
    finally:
        cleaning = router._task_clean_active_tasks
        router._loop.call_soon_threadsafe(cleaning.cancel)
        _wait_until(cleaning.done)

    assert router.node_id == _NODE_ID
    controller.final.assert_awaited_once_with("KeyReply", key="value")
    assert outgoing == (b"overlay", b"salt", b"nonce")
    channel.format_outgoing_overlay.assert_awaited_once_with(inner, "r1")


def _close_and_fail(coroutine, *args):
    coroutine.close()
    raise _Stop


@pytest.mark.parametrize(
    "method, args, loop_function",
    [
        ("_run", (), "run"),
        ("submit", (_overlay_message(),), "run_coroutine_threadsafe"),
    ],
    ids=["running the loop", "submitting a message"],
)
def test_router_event_loop_failure_is_raised(
    channel, controller, node_db_path, mocker, method, args, loop_function
):
    aio = mocker.patch(f"{_MODULE}.asyncio", wraps=asyncio)
    getattr(aio, loop_function).side_effect = _close_and_fail
    router = _router(NodeToNodeRouter, node_db_path)

    with pytest.raises(_Stop):
        getattr(router, method)(*args)
