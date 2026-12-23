"""A real node, run the way `node_pm` runs it, behind a `FakeResearcher`."""

import os
import threading
from typing import Any, Dict, List, Optional

from fedbiomed.common.constants import JOBS_FOLDER_NAME, DatasetTypes
from fedbiomed.common.jobs import JobStore
from fedbiomed.node.config import NodeComponent, NodeConfig
from fedbiomed.node.node import Node
from fedbiomed.node.node_pm import DEFAULT_NODE_ARGS
from fedbiomed.node.secagg_manager import SecaggManager

from .researcher import FakeResearcher

# Security settings of a node under test, unless a test overrides them. Set
# explicitly so the `FBM_SECURITY_*` environment of the machine has no effect.
DEFAULT_SECURITY: Dict[str, Any] = {
    "training_plan_approval": True,
    "secure_aggregation": False,
    "force_secure_aggregation": False,
    "secagg_insecure_validation": True,
    "allow_federated_analytics": True,
    "allow_preproc": True,
    "minimum_samples": 0,
}


class RunningNode:
    """A node component on disk, its `Node`, and the threads `node_pm` starts.

    The transport must already be patched to `researcher.bind`, which the
    `running_node` fixture does.
    """

    def __init__(
        self,
        root: str,
        researcher: FakeResearcher,
        name: str = "functional-node",
        security: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Creates the node component and starts the node.

        Args:
            root: Directory of the node component.
            researcher: Transport double the node is bound to.
            name: Name of the node.
            security: Overrides of `DEFAULT_SECURITY`.
        """
        self._researcher = researcher
        self._task_manager_error: Optional[BaseException] = None

        config = NodeComponent().initiate(root=root, alias=name)
        for key, value in {**DEFAULT_SECURITY, **(security or {})}.items():
            config.set("security", key, str(value))
        config.write()
        self._config = config

        self._node = Node(config, dict(DEFAULT_NODE_ARGS))
        self._node.start_protocol()
        self._task_manager = threading.Thread(
            target=self._run_task_manager, name="fbm-test-task-manager", daemon=True
        )
        self._task_manager.start()

    def _run_task_manager(self) -> None:
        """Runs the node's task loop, keeping whatever ends it for the teardown."""
        try:
            self._node.task_manager()
        except BaseException as exp:  # noqa: BLE001 - reported by the teardown
            self._task_manager_error = exp

    # --- access -----------------------------------------------------------------

    def get_node(self) -> Node:
        """The `Node` under test."""
        return self._node

    def get_config(self) -> NodeConfig:
        """Configuration of the node."""
        return self._config

    def get_node_id(self) -> str:
        """ID of the node."""
        return self._node.node_id

    def get_node_name(self) -> str:
        """Name of the node."""
        return self._node.node_name

    def get_db(self) -> str:
        """Path of the node database."""
        return self._config.getpath("default", "db")

    # --- what the node operator does, through the node's own managers --------------

    def add_csv_dataset(
        self, path: str, tags: List[str], name: str = "functional-csv"
    ) -> str:
        """Registers a CSV dataset, as `fedbiomed node dataset add` does.

        Args:
            path: CSV file.
            tags: Tags researchers search by.
            name: Dataset name.

        Returns:
            ID of the dataset.
        """
        return self._node.dataset_manager.add_database(
            name=name,
            data_type=DatasetTypes.TABULAR.value,
            tags=tags,
            description="dataset of the node functional tests",
            path=path,
        )

    def approve_training_plan(self, training_plan_id: str) -> None:
        """Approves a training plan, as the operator does from the CLI or GUI."""
        self._node.tp_security_manager.approve_training_plan(training_plan_id)

    def reject_training_plan(self, training_plan_id: str) -> None:
        """Rejects a training plan, as the operator does from the CLI or GUI."""
        self._node.tp_security_manager.reject_training_plan(training_plan_id)

    def secagg_context(
        self, element: int, secagg_id: str, experiment_id: str
    ) -> Optional[dict]:
        """The secure aggregation context the node stored, if any."""
        return SecaggManager(self.get_db(), element)().get(secagg_id, experiment_id)

    def add_secagg_context(
        self,
        element: int,
        secagg_id: str,
        experiment_id: str,
        parties: List[str],
        context: dict,
    ) -> None:
        """Stores a secure aggregation context, as a completed setup does."""
        SecaggManager(self.get_db(), element)().add(
            secagg_id, parties, context, experiment_id
        )

    def get_dataset(self, dataset_id: str, scope: str = "both") -> Optional[dict]:
        """A dataset registered or derived on the node."""
        return self._node.dataset_manager.get_dataset(dataset_id, scope=scope)

    # --- the node's jobs, as the node CLI or GUI sees them -------------------------

    def jobs(self) -> List[dict]:
        """Jobs the node recorded, newest first, read from another `JobStore`."""
        return self._job_store().list(limit=None)

    def job_of(self, request_id: str) -> Optional[dict]:
        """The job the node recorded for a request, if any."""
        return next((j for j in self.jobs() if j["request_id"] == request_id), None)

    def cancel_job(self, request_id: str, reason: str = "operator") -> Optional[dict]:
        """Flags the job of a request for cancel, as the node CLI does.

        Returns:
            The job's row, or None if no active job answers the request.
        """
        return self._job_store().request_cancel(
            request_id=request_id, source="node_cli", reason=reason
        )

    def _job_store(self) -> JobStore:
        """A store of its own on the node database, standing in for another process."""
        return JobStore(
            self.get_db(), os.path.join(self._config.root, JOBS_FOLDER_NAME)
        )

    # --- health -----------------------------------------------------------------

    def problems(self) -> List[str]:
        """What went wrong in the node's threads, for the teardown to report."""
        problems = [
            f"node message handler raised:\n{error}"
            for error in self._researcher.get_errors()
        ]
        if self._task_manager_error is not None:
            problems.append(f"task manager stopped: {self._task_manager_error!r}")
        elif not self._task_manager.is_alive():
            problems.append("task manager stopped")
        return problems

    def stop(self) -> None:
        """Stops the node's jobs, which ends its task loop, and its transport."""
        self._node.stop_jobs("functional test teardown")
        self._task_manager.join(5)
        self._researcher.close()


def data_path(root: str, name: str) -> str:
    """Path for a test data file under a node test directory."""
    folder = os.path.join(root, "data")
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, name)
