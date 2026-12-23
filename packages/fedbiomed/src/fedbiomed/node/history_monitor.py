# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

"""
Send information from node to researcher during the training
"""

from typing import Dict, Union

from fedbiomed.common.jobs import JobContext, JobTopic
from fedbiomed.common.logger import logger
from fedbiomed.common.message import Scalar


class HistoryMonitor:
    """Publishes training feedback on the event bus of the running job."""

    def __init__(self, ctx: JobContext, node_id: str, node_name: str):
        """Simple constructor for the class.

        Args:
            ctx: Context of the training job; gives the experiment and researcher.
            node_id: Unique ID of this node
            node_name: Name of this node
        """
        self._ctx = ctx
        self._node_id = node_id
        self._node_name = node_name
        self.experiment_id = ctx.job.get("experiment_id")
        self.researcher_id = ctx.job.get("owner_id")

        logger.debug(
            "Initialized history monitor for: node=%s experiment=%s researcher=%s",
            self._node_id,
            self.experiment_id,
            self.researcher_id,
        )

    def add_scalar(
        self,
        metric: Dict[str, Union[int, float]],
        iteration: int,
        epoch: int,
        total_samples: int,
        batch_samples: int,
        num_batches: int,
        num_samples_trained: int = None,
        train: bool = False,
        test: bool = False,
        test_on_global_updates: bool = False,
        test_on_local_updates: bool = False,
    ) -> None:
        """Publishes a scalar value on the `job.log.scalar` topic of the job.

        Args:
            metric:  recorded value
            iteration: current epoch iteration.
            epoch: current epoch
            total_samples: number of samples in the dataset
            batch_samples: number of samples in the batch
            num_batches: number of batches in an epoch
            num_samples_trained: number of samples used for training
            train: whether the value is a training metric
            test: whether the value is a validation metric
            test_on_global_updates: validation on aggregated parameters
            test_on_local_updates: validation on locally updated parameters

        Raises:
            FedbiomedMessageError: a value has a wrong type.
        """
        # Built here so that a wrong value fails the caller, as before
        scalar = Scalar(
            node_id=self._node_id,
            node_name=self._node_name,
            experiment_id=self.experiment_id,
            train=train,
            test=test,
            test_on_global_updates=test_on_global_updates,
            test_on_local_updates=test_on_local_updates,
            metric=metric,
            iteration=iteration,
            epoch=epoch,
            num_samples_trained=num_samples_trained,
            total_samples=total_samples,
            batch_samples=batch_samples,
            num_batches=num_batches,
        )
        self._ctx.publish(JobTopic.LOG_SCALAR, scalar.get_dict())
