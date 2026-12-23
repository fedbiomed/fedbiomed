# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

"""Training job of the node component."""

import time
import traceback
from typing import TYPE_CHECKING

from fedbiomed.common.constants import ErrorNumbers
from fedbiomed.common.jobs import JobContext
from fedbiomed.common.logger import logger
from fedbiomed.common.message import ErrorMessage, Message, TrainRequest
from fedbiomed.node.history_monitor import HistoryMonitor
from fedbiomed.node.round import Round

from ._base_job import NodeJobDeps, _NodeJob

if TYPE_CHECKING:
    from fedbiomed.node.node import NodeContext


class TrainJob(_NodeJob):
    """Runs a training round."""

    kind = TrainRequest.__name__

    def __init__(
        self,
        request: TrainRequest,
        node_id: str,
        node_name: str,
        node_context: "NodeContext",
        node_args: dict,
        history_monitor: HistoryMonitor,
    ) -> None:
        """Initialize.

        Args:
            request: Training request.
            node_id: Node id.
            node_name: Node name.
            node_context: Configuration, datasets and training plans of the node.
            node_args: Command line arguments of the node.
            history_monitor: Sends the training scalars to the researcher.
        """
        super().__init__(request, node_id, node_name)
        self._config = node_context.config
        self._dataset_manager = node_context.dataset_manager
        self._tp_security_manager = node_context.tp_security_manager
        self._node_args = node_args
        self._history_monitor = history_monitor

    @classmethod
    def create(
        cls, ctx: JobContext, request: TrainRequest, deps: NodeJobDeps
    ) -> "TrainJob":
        return cls(
            request,
            deps.node_id,
            deps.node_name,
            node_context=deps.context,
            node_args=deps.node_args,
            history_monitor=HistoryMonitor(ctx, deps.node_id, deps.node_name),
        )

    def run(self) -> Message:
        request = self._request
        round_ = self._build_round()
        if isinstance(round_, ErrorMessage):
            return round_

        config = self._config
        start_time = time.time()
        logger.security_event(
            operation="training_round_start",
            status="initiated",
            dataset_id=round_.dataset_entry.get("dataset_id"),
            training_plan_id=request.get_param("training_plan_class"),
            round_number=request.round,
        )
        logger.debug(
            "Starting node training req=%s experiment=%s round=%s dataset=%s plan=%s",
            request.request_id,
            request.experiment_id,
            request.round,
            round_.dataset_entry.get("dataset_id"),
            request.get_param("training_plan_class"),
        )
        reply = round_.run_model_training(
            tp_approval=config.getbool("security", "training_plan_approval"),
            secagg_insecure_validation=config.getbool(
                "security", "secagg_insecure_validation"
            ),
            secagg_active=config.getbool("security", "secure_aggregation"),
            force_secagg=config.getbool("security", "force_secure_aggregation"),
            secagg_arguments=request.get_param("secagg_arguments"),
        )
        reply.request_id = request.request_id

        duration_seconds = time.time() - start_time
        logger.security_event(
            operation="training_round_complete",
            status="success",
            dataset_id=round_.dataset_entry.get("dataset_id"),
            training_plan_id=request.get_param("training_plan_class"),
            round_number=request.round,
            duration_seconds=round(duration_seconds, 2),
        )
        logger.debug(
            "Finished node training req=%s experiment=%s round=%s reply_type=%s success=%s duration_s=%.2f",
            request.request_id,
            request.experiment_id,
            request.round,
            reply.__class__.__name__,
            getattr(reply, "success", None),
            duration_seconds,
        )
        return reply

    def _build_round(self) -> Round | ErrorMessage:
        """Builds the round of the request, or the error reply if it cannot."""
        request = self._request
        dataset_id = request.get_param("dataset_id")
        data = self._dataset_manager.get_dataset(dataset_id, scope="both")
        if data is None:
            return self._error(
                ErrorNumbers.FB313,
                f"{ErrorNumbers.FB313.value}: Did not find proper data in local "
                f"datasets on node={self._node_id} for dataset_id={dataset_id}",
            )
        logger.debug(
            "Preparing training round req=%s experiment=%s round=%s dataset=%s training_plan=%s training=%s state_id=%s has_aux_var=%s",
            request.request_id,
            request.experiment_id,
            request.round,
            dataset_id,
            request.get_param("training_plan_class"),
            bool(request.get_param("training")),
            request.get_param("state_id"),
            request.get_param("optim_aux_var") is not None,
        )

        dlp_and_loading_block_metadata = None
        if "dlp_id" in data:
            dlp_and_loading_block_metadata = self._dataset_manager.get_dlp_by_id(
                data["dlp_id"]
            )
        else:
            logger.debug("No data loading plan metadata for dataset=%s", dataset_id)

        round_ = Round(
            root_dir=self._config.root,
            db=self._config.getpath("default", "db"),
            node_id=self._node_id,
            node_name=self._node_name,
            training_plan=request.get_param("training_plan"),
            training_plan_class=request.get_param("training_plan_class"),
            model_kwargs=request.get_param("model_args") or {},
            training_kwargs=request.get_param("training_args") or {},
            training=request.get_param("training") or False,
            dataset_entry=data,
            params=request.get_param("params"),
            experiment_id=request.get_param("experiment_id"),
            researcher_id=request.get_param("researcher_id"),
            history_monitor=self._history_monitor,
            aggregator_args=request.get_param("aggregator_args") or None,
            node_args=self._node_args,
            tp_security_manager=self._tp_security_manager,
            random_seed=request.get_param("random_seed"),
            round_number=request.get_param("round"),
            dlp_and_loading_block_metadata=dlp_and_loading_block_metadata,
            aux_vars=request.get_param("optim_aux_var"),
        )

        try:
            err_msg = round_.initialize_arguments(request.get_param("state_id"))
        except Exception:
            logger.debug(
                f"Training round initialize arguments error. Details are: {traceback.format_exc()}"
            )
            return self._error(
                ErrorNumbers.FB300,
                f"{ErrorNumbers.FB300.value}: Could not initialize arguments",
            )
        if err_msg is not None:
            return self._error(
                ErrorNumbers.FB300,
                f"{ErrorNumbers.FB300.value}: Could not initialize arguments for "
                f"training round: {err_msg}",
            )
        return round_
