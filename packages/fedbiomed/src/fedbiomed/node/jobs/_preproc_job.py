# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

"""
Implementation of Preprocess Job class of the node component
"""

from typing import Callable, Dict

from fedbiomed.common.constants import (
    ErrorNumbers,
    HarmonizationStep,
    PreprocType,
)
from fedbiomed.common.jobs import JobContext
from fedbiomed.common.logger import logger
from fedbiomed.common.message import ErrorMessage, PreprocReply, PreprocRequest
from fedbiomed.node.dataset_manager import DatasetManager
from fedbiomed.node.node_state_manager import NodeStateManager

from ._base_job import NodeJobDeps, _DatasetJob
from ._fedcombat_jobs import _FedCombatJobs

_preproc_type_to_jobs: Dict[PreprocType, Callable] = {
    # PreprocType.NONE is not valid here
    PreprocType.FEDCOMBAT: _FedCombatJobs,
    # To be added in the future: other preprocessing types and their corresponding job classes
}
_preproc_type_to_steps: Dict[PreprocType, Callable] = {
    # PreprocType.NONE is not valid here
    PreprocType.FEDCOMBAT: HarmonizationStep,
    # To be added in the future: other preprocessing types and their corresponding steps
}


class PreprocJob(_DatasetJob):
    """
    This class represents the preprocessing part executed by a node in a given preprocessing job.
    """

    kind = PreprocRequest.__name__

    def __init__(
        self,
        root_dir: str,
        dataset_manager: DatasetManager,
        node_id: str,
        node_name: str,
        request: PreprocRequest,
        db: str,
        allow_preproc: bool,
    ) -> None:
        """Constructor of the class

        Args:
            root_dir: Root fedbiomed directory where node instance files will be stored.
            dataset_manager: DatasetManager instance to retrieve datasets
            node_id: Node id
            node_name: Node name (Hospital name)
            request: FARequest message object containing all information about the FA task
            db: Database path to save node state if needed
            allow_preproc: True if preprocessing is allowed on this node, False otherwise
        """
        super().__init__(root_dir, dataset_manager, node_id, node_name, request)

        self._experiment_id = request.experiment_id
        self._preproc_type_raw = request.preproc_type
        self._preproc_step_raw = request.preproc_step
        self._preproc_id = request.preproc_id
        self._preproc_args_raw = request.preproc_args
        self._state_id = request.state_id
        self._db = db
        self._allow_preproc = allow_preproc

    @classmethod
    def create(
        cls, ctx: JobContext, request: PreprocRequest, deps: NodeJobDeps
    ) -> "PreprocJob":
        config = deps.context.config
        return cls(
            root_dir=config.root,
            dataset_manager=deps.context.dataset_manager,
            node_id=deps.node_id,
            node_name=deps.node_name,
            request=request,
            db=config.getpath("default", "db"),
            allow_preproc=config.getbool("security", "allow_preproc"),
        )

    def run(self) -> PreprocReply | ErrorMessage:
        """Execute preprocessing job.

        Returns:
            PreprocReply message if successful, ErrorMessage otherwise.
        """
        logger.security_event(operation="preprocessing_start", status="initiated")
        reply = self._run_preprocessing()
        logger.security_event(operation="preprocessing_complete", status="success")
        return reply

    def _run_preprocessing(self) -> PreprocReply | ErrorMessage:
        logger.security_event(
            operation="preprocessing_job_received",
            status="received",
            researcher_id=self._researcher_id,
            experiment_id=self._experiment_id,
            dataset_id=self._dataset_id,
            preproc_id=self._preproc_id,
            request_id=self._request_id,
        )

        if not self._allow_preproc:
            return self._build_error_msg(
                "Preprocessing is not allowed on this node by node configuration for "
                f"experiment {self._experiment_id} with preproc_id {self._preproc_id}",
                errnum=ErrorNumbers.FB326,
            )

        # Further check message parameters if needed
        try:
            self._preproc_type = PreprocType(self._preproc_type_raw)
        except ValueError as e:
            msg = (
                f"Received invalid preproc_type: {self._preproc_type_raw} for"
                f"experiment={self._experiment_id} with preproc_id={self._preproc_id}"
            )
            logger.debug(f"{msg}: {e}")
            return self._build_error_msg(
                msg,
                errnum=ErrorNumbers.FB326,
            )
        try:
            preproc_type_jobs = _preproc_type_to_jobs[self._preproc_type]
            preproc_type_steps = _preproc_type_to_steps[self._preproc_type]
        except KeyError as e:
            msg = (
                f"Unsupported preprocessing type: {self._preproc_type.name} for "
                f"experiment={self._experiment_id} with preproc_id={self._preproc_id}"
            )
            logger.debug(f"{msg}: {e}")
            return self._build_error_msg(
                msg,
                errnum=ErrorNumbers.FB326,
            )
        try:
            self._preproc_step = preproc_type_steps(self._preproc_step_raw)
        except ValueError as e:
            msg = (
                f"Received invalid preproc_step: {self._preproc_step_raw} for "
                f"experiment={self._experiment_id} with preproc_id={self._preproc_id}"
            )
            logger.debug(f"{msg}: {e}")
            return self._build_error_msg(
                msg,
                errnum=ErrorNumbers.FB326,
            )

        # Here we can check content of some preproc_args
        # Only checks common to all preproc types and steps can be implemented here,
        # otherwise the check should be done in the specific preproc implementation
        self._preproc_args = self._preproc_args_raw

        # Check that dataset exists in local dataset registry and get its type
        dataset_entry = self._dataset_manager.get_dataset(
            self._dataset_id, scope="both"
        )
        if not isinstance(dataset_entry, dict):
            return self._build_error_msg(
                f"Dataset with id={self._dataset_id} not found in local database for "
                f"experiment={self._experiment_id} with preproc_id={self._preproc_id}",
                errnum=ErrorNumbers.FB326,
            )
        dataset_type = dataset_entry.get("data_type")

        try:
            node_state_manager = NodeStateManager(
                dir=self._dir,
                node_id=self._node_id,
                db_path=self._db,
            )
            node_state_manager.initialize(
                previous_state_id=self._state_id, testing=False
            )
        except Exception as e:
            msg = (
                f"Preprocessing job failed for {self._preproc_type.name} "
                f"step={self._preproc_step_raw}/{self._preproc_step.name} "
                f"for experiment={self._experiment_id} with preproc_id={self._preproc_id}: "
                f"failed to initialize node state manager"
            )
            logger.debug(f"{msg}: {e}")
            return self._build_error_msg(
                msg,
                errnum=ErrorNumbers.FB326,
            )

        exclude_args = ["biological_model", "global_bias_model"]
        filtered_args = {
            k: v for k, v in self._preproc_args.items() if k not in exclude_args
        }
        logger.debug(
            f"Preprocessing starting for {self._preproc_type.name} "
            f"step={self._preproc_step_raw}/{self._preproc_step.name} "
            f"with request id={self._request_id} preproc_id={self._preproc_id} dataset_id={self._dataset_id} "
            f"preproc_args={filtered_args} except {exclude_args} and dataset_type={dataset_type}"
        )
        logger.security_event(
            operation="preprocessing_job_starting",
            status="start",
            researcher_id=self._researcher_id,
            experiment_id=self._experiment_id,
            dataset_id=self._dataset_id,
            preproc_id=self._preproc_id,
            request_id=self._request_id,
            preproc_type=self._preproc_type.name,
            preproc_step=self._preproc_step.name,
        )
        try:
            preproc_job_class = preproc_type_jobs(
                root_dir=self._dir,
                experiment_id=self._experiment_id,
                preproc_id=self._preproc_id,
                researcher_id=self._researcher_id,
                node_state_manager=node_state_manager,
                dataset_manager=self._dataset_manager,
                dataset_entry=dataset_entry,
            )
            preproc_output = preproc_job_class(
                harmonization_step=self._preproc_step,
                dataset_type=dataset_type,
                params=self._preproc_args,
            )
        except Exception as e:
            msg = (
                f"Preprocessing job failed for {self._preproc_type.name} "
                f"step={self._preproc_step_raw}/{self._preproc_step.name} "
                f"for experiment={self._experiment_id} with preproc_id={self._preproc_id}: cannot execute preprocessing"
            )
            logger.debug(f"{msg}: {e}")
            return self._build_error_msg(
                msg,
                errnum=ErrorNumbers.FB326,
            )

        logger.security_event(
            operation="preprocessing_job_finished",
            status="finished",
            researcher_id=self._researcher_id,
            experiment_id=self._experiment_id,
            dataset_id=self._dataset_id,
            preproc_id=self._preproc_id,
            request_id=self._request_id,
            preproc_type=self._preproc_type.name,
            preproc_step=self._preproc_step.name,
        )

        msg = (
            f"Preprocessing type={self._preproc_type.name} step={self._preproc_step_raw}/{self._preproc_step.name} "
            f"for preproc_id={self._preproc_id}"
        )

        preproc_output_summary = {
            "type": type(preproc_output).__name__,
            "keys": list(preproc_output.keys()),
        }

        logger.info(
            f"Preprocessing executed successfully for {self._preproc_type.name} "
            f"step={self._preproc_step_raw}/{self._preproc_step.name} "
            f"with request id={self._request_id} preproc_id={self._preproc_id} dataset_id={self._dataset_id} "
            f"preproc_args={filtered_args} except {exclude_args} and output_summary={preproc_output_summary}"
        )
        try:
            return PreprocReply(
                request_id=self._request_id,
                researcher_id=self._researcher_id,
                experiment_id=self._experiment_id,
                node_id=self._node_id,
                node_name=self._node_name,
                msg=msg,
                preproc_output=preproc_output,
                state_id=node_state_manager.state_id,
            )
        except Exception as e:
            msg = (
                f"Preprocessing job failed for {self._preproc_type.name} "
                f"step={self._preproc_step_raw}/{self._preproc_step.name} "
                f"for experiment={self._experiment_id} with preproc_id={self._preproc_id}: cannot build reply message"
            )
            logger.debug(f"{msg}: {e}")
            return self._build_error_msg(
                msg,
                errnum=ErrorNumbers.FB326,
            )
