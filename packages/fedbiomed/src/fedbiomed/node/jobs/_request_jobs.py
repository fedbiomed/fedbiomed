# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

"""Immediate jobs of the node: answered within seconds, never behind a training."""

from fedbiomed.common.jobs import JobContext
from fedbiomed.common.message import (
    ApprovalRequest,
    ListReply,
    ListRequest,
    Message,
    PingReply,
    PingRequest,
    RequestReply,
    SearchReply,
    SearchRequest,
    TrainingPlanStatusRequest,
)
from fedbiomed.node.dataset_manager import DatasetManager
from fedbiomed.node.training_plan_security_manager import TrainingPlanSecurityManager

from ._base_job import IMMEDIATE, NodeJobDeps, _NodeJob


class PingJob(_NodeJob):
    """Answers a ping."""

    kind = PingRequest.__name__
    queue = IMMEDIATE

    def run(self) -> PingReply:
        return PingReply(
            request_id=self._request_id,
            researcher_id=self._researcher_id,
            node_id=self._node_id,
            node_name=self._node_name,
        )


class _DatasetsJob(_NodeJob):
    """Immediate job on the node's dataset registry."""

    queue = IMMEDIATE

    def __init__(
        self,
        request: RequestReply,
        node_id: str,
        node_name: str,
        dataset_manager: DatasetManager,
    ) -> None:
        super().__init__(request, node_id, node_name)
        self._dataset_manager = dataset_manager

    @classmethod
    def create(
        cls, ctx: JobContext, request: RequestReply, deps: NodeJobDeps
    ) -> "_DatasetsJob":
        return cls(request, deps.node_id, deps.node_name, deps.context.dataset_manager)


class SearchJob(_DatasetsJob):
    """Lists the datasets matching the requested tags."""

    kind = SearchRequest.__name__

    def run(self) -> SearchReply:
        databases = self._dataset_manager.search_by_tags(self._request.tags)
        if len(databases) != 0:
            databases = self._dataset_manager.obfuscate_private_information(databases)
        return SearchReply(
            request_id=self._request_id,
            node_id=self._node_id,
            node_name=self._node_name,
            researcher_id=self._researcher_id,
            databases=databases,
            count=len(databases),
        )


class ListJob(_DatasetsJob):
    """Lists the node's datasets."""

    kind = ListRequest.__name__

    def run(self) -> ListReply:
        databases = self._dataset_manager.list_my_datasets(verbose=False)
        databases = self._dataset_manager.obfuscate_private_information(databases)
        return ListReply(
            success=True,
            request_id=self._request_id,
            node_id=self._node_id,
            node_name=self._node_name,
            researcher_id=self._researcher_id,
            databases=databases,
            count=len(databases),
        )


class _TrainingPlansJob(_NodeJob):
    """Immediate job answered by the training plan security manager."""

    queue = IMMEDIATE

    def __init__(
        self,
        request: RequestReply,
        node_id: str,
        node_name: str,
        tp_security_manager: TrainingPlanSecurityManager,
    ) -> None:
        super().__init__(request, node_id, node_name)
        self._tp_security_manager = tp_security_manager

    @classmethod
    def create(
        cls, ctx: JobContext, request: RequestReply, deps: NodeJobDeps
    ) -> "_TrainingPlansJob":
        return cls(
            request, deps.node_id, deps.node_name, deps.context.tp_security_manager
        )


class ApprovalJob(_TrainingPlansJob):
    """Registers a training plan for approval."""

    kind = ApprovalRequest.__name__

    def run(self) -> Message:
        return self._tp_security_manager.reply_training_plan_approval_request(
            self._request
        )


class TrainingPlanStatusJob(_TrainingPlansJob):
    """Tells the approval status of a training plan."""

    kind = TrainingPlanStatusRequest.__name__

    def run(self) -> Message:
        return self._tp_security_manager.reply_training_plan_status_request(
            self._request
        )
