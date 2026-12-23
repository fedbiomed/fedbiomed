# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

import os
import tempfile
import uuid
from typing import Dict

from python_minifier import minify

from fedbiomed.common.constants import TrainingPlanApprovalStatus
from fedbiomed.common.logger import logger
from fedbiomed.common.message import ApprovalRequest, TrainingPlanStatusRequest
from fedbiomed.common.training_plans import BaseTrainingPlan
from fedbiomed.common.utils import import_class_object_from_file
from fedbiomed.researcher.requests import DiscardOnTimeout, RequestPolicy

from ._job import Job


class TrainingPlanApproveJob(Job):
    """Submit a training plan for review by node operators."""

    def __init__(
        self,
        training_plan: BaseTrainingPlan,
        description: str,
        *,
        policies: list[RequestPolicy] | None = None,
        **kwargs,
    ) -> None:
        """Initialize the approval request.

        Args:
            training_plan: Training plan instance to submit.
            description: Description for the reviewer.
            policies: Override the five-second timeout. An empty list disables it.
            **kwargs: Arguments forwarded to Job.
        """
        super().__init__(**kwargs)
        self._policies = [DiscardOnTimeout(5)] if policies is None else policies
        self._training_plan = training_plan
        self._description = description

    def execute(self) -> dict[str, dict]:
        """Submit the plan for approval.

        Returns:
            Submission replies by node ID, or an empty dict if preparation fails.
        """
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = os.path.join(tmp_dir, f"model_{uuid.uuid4()}.py")
            try:
                self._training_plan.save_code(path)
            except Exception as exc:
                logger.error(f"Cannot save the training plan to a local tmp dir: {exc}")
                return {}

            try:
                _, plan = import_class_object_from_file(
                    path, self._training_plan.__class__.__name__
                )
                source = plan.source()
            except Exception as exc:
                logger.error(f"Cannot instantiate the training plan: {exc}")
                return {}

        # Validate the source, then submit the original code for node review.
        try:
            minify(
                source,
                remove_annotations=False,
                combine_imports=False,
                remove_pass=False,
                hoist_literals=False,
                remove_object_base=True,
                rename_locals=False,
            )
        except Exception as exc:
            logger.error(f"This file is not a python file ({exc})")
            return {}

        message = ApprovalRequest(
            researcher_id=self._researcher_id,
            description=str(self._description),
            training_plan=source,
        )
        with self._reqs.send(
            message, self._node_filter, policies=self._policies
        ) as request:
            for node_id, error in request.errors().items():
                logger.info(
                    f"Node ({node_id}) has returned error {error.errnum}, {error.extra_msg}"
                )
            return {
                node_id: reply.get_dict()
                for node_id, reply in request.replies().items()
            }


class TrainingPlanCheckJob(Job):
    """Task for checking if nodes accept running a given
    [TrainingPlan][fedbiomed.common.training_plans.BaseTrainingPlan].
    """

    def __init__(self, experiment_id: str, training_plan: BaseTrainingPlan, **kwargs):
        """Constructor of the class.

        Args:
            experiment_id: unique ID of this experiment
            training_plan: an instance of a TrainingPlan object
            **kwargs: Named arguments of parent class. Please see
                [`Job`][fedbiomed.researcher.federated_workflows.jobs.Job]

        """
        super().__init__(**kwargs)
        self._policies = [DiscardOnTimeout(5)]  # specific policy for TrainingApproval
        self._experiment_id = experiment_id
        self._training_plan = training_plan

    def execute(self) -> Dict:
        """Checks whether model is approved or not.

        This method sends `training-plan-status` request to the nodes. It should be run before running experiment.
        So, researchers can find out if their model has been approved

        Returns:
            A dict of `Message` objects indexed by node ID, one for each job's nodes
        """

        message = TrainingPlanStatusRequest(
            **{
                "researcher_id": self._researcher_id,
                "experiment_id": self._experiment_id,
                "training_plan": self._training_plan.source(),
            }
        )

        # Send message to each node that has been found after dataset search request
        # TODO: add timer to compute request time
        with self._reqs.send(
            message, self._nodes, policies=self._policies
        ) as federated_req:
            replies = federated_req.replies()

            for node_id, reply in replies.items():
                if reply.success is True:
                    if reply.approval_obligation is True:
                        if reply.status == TrainingPlanApprovalStatus.APPROVED.value:
                            logger.info(
                                f"Training plan has been approved by the node: {node_id}"
                            )
                        else:
                            logger.warning(
                                f"Training plan has NOT been approved by the node: {node_id}."
                                + f"Training plan status : {reply.status}"
                            )
                    else:
                        logger.info(
                            f"Training plan approval is not required by the node: {node_id}"
                        )
                else:
                    logger.warning(f"Node : {node_id} : {reply.msg}")

        # Get the nodes that haven't replied training-plan-status request
        non_replied_nodes = list(set(self._nodes) - set(replies.keys()))
        if non_replied_nodes:
            logger.warning(
                f"Request for checking training plan status hasn't been replied \
                             by the nodes: {non_replied_nodes}. You might get error \
                                 while running your experiment. "
            )

        return replies
