import asyncio
import threading
import unittest
from unittest.mock import ANY, MagicMock, patch

from fedbiomed.common.exceptions import FedbiomedCommunicationError
from fedbiomed.common.message import SearchReply
from fedbiomed.transport.controller import (
    GrpcAsyncTaskController,
    GrpcController,
    ResearcherCredentials,
)

message = SearchReply(
    researcher_id="researcher-id",
    node_id="node-id",
    node_name="node-name",
    databases=[],
    count=0,
)


class TestGrpcAsyncTaskController(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.r_id = "researcher-id"
        self.client_patch = patch(
            "fedbiomed.transport.controller.GrpcClient", autospec=True
        )
        self.client_mock = self.client_patch.start()

        self.on_message = MagicMock()
        self.controller = GrpcAsyncTaskController(
            node_id="test-id",
            on_message=self.on_message,
            researchers=[ResearcherCredentials(host="localhost", port="50051")],
            debug=False,
        )

        self.controller._ip_id_map = {self.r_id: "localhost:50051"}

        f = asyncio.Future()
        f.set_result(True)

        self.client_mock.return_value.start.return_value = f

    def tearDown(self) -> None:
        self.client_patch.stop()

    async def test_grpc_async_controller_01_start(self):
        f = asyncio.Future()
        f.set_result(True)

        self.client_mock.return_value.start.return_value = f
        await self.controller.start()
        self.client_mock.return_value.start.assert_called_once()

    async def test_grpc_async_controller_02_send(self):
        await self.controller.start()
        self.client_mock.return_value.start.assert_called_once()
        await self.controller.send(message=message)
        self.client_mock.return_value.send.assert_called_once_with(message)

        # Broadcast
        self.client_mock.return_value.send.reset_mock()
        await self.controller.send(message=message, broadcast=True)
        self.client_mock.return_value.send.assert_called_once_with(message)

    async def test_grpc_async_controller_03_update_id_map(self):
        await self.controller.start()
        await self.controller._update_id_ip_map(id_=self.r_id, ip="localhost:50052")
        self.assertEqual(self.controller._ip_id_map[self.r_id], "localhost:50052")

    async def test_grpc_async_controller_04_is_connected(self):
        task = MagicMock()
        task.done.return_value = False
        type(self.client_mock.return_value).tasks = [task]
        await self.controller.start()
        self.assertTrue(await self.controller.is_connected())


class TestGrpcController(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.async_patch = patch(
            "fedbiomed.transport.controller.asyncio", autospec=True
        )
        self.thread_patch = patch(
            "fedbiomed.transport.controller.threading.Thread", autospec=True
        )
        # Sync mocks so `super().send()`/`super().start()` in the GrpcController
        # wrappers do not create un-awaited coroutines when `asyncio` is mocked out.
        self.send_patch = patch(
            "fedbiomed.transport.controller.GrpcAsyncTaskController.send",
            new_callable=MagicMock,
        )
        self.start_patch = patch(
            "fedbiomed.transport.controller.GrpcAsyncTaskController.start",
            new_callable=MagicMock,
        )

        self.async_mock = self.async_patch.start()
        self.thread_mock = self.thread_patch.start()
        self.send_mock = self.send_patch.start()
        self.start_mock = self.start_patch.start()

        self.on_message = MagicMock()

        self.controller = GrpcController(
            node_id="test-id",
            on_message=self.on_message,
            researchers=[ResearcherCredentials(host="localhost", port="50051")],
            debug=False,
        )

    def tearDown(self) -> None:
        self.async_patch.stop()
        self.thread_patch.stop()
        self.send_patch.stop()
        self.start_patch.stop()

        return super().tearDown()

    def test_grpc_controller_01_start(self):
        self.controller.start()
        self.thread_mock.return_value.start.assert_called_once()

    def test_grpc_controller_02_private_run(self):
        on_finish = MagicMock()
        self.controller._run(on_finish=on_finish)
        self.async_mock.run.assert_called_once()

        self.async_mock.run.side_effect = Exception
        self.controller._run(on_finish=on_finish)
        on_finish.assert_called_once()

    def test_grpc_controller_03_send(self):
        invalid_message = {}
        with self.assertRaises(FedbiomedCommunicationError):
            self.controller.send(invalid_message)

        # is_started not set
        with self.assertRaises(FedbiomedCommunicationError):
            self.controller.send(message)

        # is_started is set

        self.controller._is_started.set()
        self.controller.send(message)
        self.async_mock.run_coroutine_threadsafe.assert_called_once_with(
            ANY, self.controller._loop
        )

    def test_grpc_controller_04_is_connected(self):
        with self.assertRaises(FedbiomedCommunicationError):
            self.controller.is_connected()

        self.controller.start()
        self.controller._is_started.set()
        self.thread_mock.return_value.is_alive.return_value = False
        self.assertFalse(self.controller.is_connected())

        self.controller.start()
        self.controller._is_started.set()
        self.thread_mock.return_value.is_alive.return_value = True
        future_mock = MagicMock()
        future_mock.result.return_value = True
        self.async_mock.run_coroutine_threadsafe.return_value = future_mock
        # Sync mock so `super().is_connected()` does not create an un-awaited
        # coroutine when `run_coroutine_threadsafe` is mocked out.
        with patch(
            "fedbiomed.transport.controller.GrpcAsyncTaskController.is_connected",
            new_callable=MagicMock,
        ):
            self.assertTrue(self.controller.is_connected())


class TestGrpcConnectionCheck(unittest.IsolatedAsyncioTestCase):
    """Run the controller on a real event loop without opening network connections."""

    async def asyncSetUp(self):
        self.controller = GrpcController("test-id", [], on_message=lambda msg: None)
        self.controller._thread = threading.current_thread()
        await GrpcAsyncTaskController.start(self.controller)

    async def test_rejects_blocking_check_on_own_loop(self):
        with self.assertRaisesRegex(FedbiomedCommunicationError, "event loop thread"):
            self.controller.is_connected()

    async def test_check_from_another_thread(self):
        self.assertTrue(await asyncio.to_thread(self.controller.is_connected))

    async def test_unresponsive_check_returns_false(self):
        # Release the lock even if a regression removes the controller's timeout.
        async with self.controller._clients_lock:
            connected = await asyncio.wait_for(
                asyncio.to_thread(self.controller.is_connected), timeout=5
            )
        self.assertFalse(connected)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
