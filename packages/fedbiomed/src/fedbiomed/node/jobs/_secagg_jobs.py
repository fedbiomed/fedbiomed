# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

"""Secure aggregation jobs of the node component."""

import traceback
from typing import TYPE_CHECKING

from fedbiomed.common.constants import ErrorNumbers
from fedbiomed.common.jobs import JobContext
from fedbiomed.common.logger import logger
from fedbiomed.common.message import (
    AdditiveSSSetupRequest,
    Message,
    SecaggDeleteReply,
    SecaggDeleteRequest,
    SecaggRequest,
)
from fedbiomed.common.synchro import EventWaitExchange
from fedbiomed.node.secagg import SecaggSetup
from fedbiomed.node.secagg_manager import SecaggManager

from ._base_job import IMMEDIATE, NodeJobDeps, _NodeJob

if TYPE_CHECKING:
    from fedbiomed.node.requests import NodeToNodeRouter
    from fedbiomed.transport.controller import GrpcController


class SecaggSetupJob(_NodeJob):
    """Sets up a secure aggregation context with the other nodes."""

    kind = SecaggRequest.__name__

    def __init__(
        self,
        request: SecaggRequest,
        node_id: str,
        node_name: str,
        db: str,
        n2n_router: "NodeToNodeRouter",
        grpc_client: "GrpcController",
        pending_requests: EventWaitExchange,
        controller_data: EventWaitExchange,
    ) -> None:
        """Initialize.

        Args:
            request: Setup request.
            node_id: Node id.
            node_name: Node name.
            db: Path of the node database.
            n2n_router: Routes the messages of the other nodes.
            grpc_client: Sends to the researcher.
            pending_requests: Replies awaited from the other nodes.
            controller_data: Data shared with the node-to-node controller.
        """
        super().__init__(request, node_id, node_name)
        self._db = db
        self._n2n_router = n2n_router
        self._grpc_client = grpc_client
        self._pending_requests = pending_requests
        self._controller_data = controller_data

    @classmethod
    def create(
        cls, ctx: JobContext, request: SecaggRequest, deps: NodeJobDeps
    ) -> "SecaggSetupJob":
        return cls(
            request,
            deps.node_id,
            deps.node_name,
            db=deps.context.config.getpath("default", "db"),
            n2n_router=deps.n2n_router,
            grpc_client=deps.grpc_client,
            pending_requests=deps.pending_requests,
            controller_data=deps.controller_data,
        )

    def run(self) -> Message:
        secagg_id = getattr(self._request, "secagg_id", None)
        logger.security_event(
            operation="secagg_setup_start", status="initiated", secagg_id=secagg_id
        )
        reply = self._setup()
        logger.security_event(
            operation="secagg_setup_complete", status="success", secagg_id=secagg_id
        )
        return reply

    def _setup(self) -> Message:
        request = self._request
        setup_arguments = request.get_dict()
        setup_arguments.pop("protocol_version")
        setup_arguments.pop("request_id")
        # Needed when using node to node communications
        setup_arguments.update(
            {
                "db": self._db,
                "node_id": self._node_id,
                "node_name": self._node_name,
                "n2n_router": self._n2n_router,
                "grpc_client": self._grpc_client,
                "pending_requests": self._pending_requests,
                "controller_data": self._controller_data,
            }
        )

        try:
            reply = SecaggSetup(**setup_arguments)().setup()
        except Exception as error_message:
            logger.error(
                "Secure aggregation setup failed on node=%s req=%s researcher=%s error=%s",
                self._node_id,
                request.request_id,
                request.researcher_id,
                repr(error_message),
            )
            logger.debug(
                "Secure aggregation setup traceback: %s", traceback.format_exc()
            )
            return self._error(ErrorNumbers.FB318, str(error_message))

        reply.request_id = request.request_id
        return reply


class AdditiveSSSetupJob(SecaggSetupJob):
    """Sets up an additive secret sharing context with the other nodes."""

    kind = AdditiveSSSetupRequest.__name__


class SecaggDeleteJob(_NodeJob):
    """Deletes a secure aggregation context element."""

    kind = SecaggDeleteRequest.__name__
    queue = IMMEDIATE

    def __init__(
        self, request: SecaggDeleteRequest, node_id: str, node_name: str, db: str
    ) -> None:
        """Initialize.

        Args:
            request: Delete request.
            node_id: Node id.
            node_name: Node name.
            db: Path of the node database.
        """
        super().__init__(request, node_id, node_name)
        self._db = db

    @classmethod
    def create(
        cls, ctx: JobContext, request: SecaggDeleteRequest, deps: NodeJobDeps
    ) -> "SecaggDeleteJob":
        return cls(
            request,
            deps.node_id,
            deps.node_name,
            db=deps.context.config.getpath("default", "db"),
        )

    def run(self) -> Message:
        request = self._request
        secagg_id = request.secagg_id
        secagg_manager = SecaggManager(
            db=self._db, element=request.get_param("element")
        )()
        removed = secagg_manager.remove(
            secagg_id=secagg_id, experiment_id=request.get_param("experiment_id")
        )
        if not removed:
            return self._error(
                ErrorNumbers.FB321,
                f"{ErrorNumbers.FB321.value}: no such secagg context element in "
                f"node database for node_id={self._node_id} for "
                f"hospital={self._node_name} secagg_id={secagg_id}",
            )
        return SecaggDeleteReply(
            node_id=self._node_id,
            node_name=self._node_name,
            researcher_id=request.researcher_id,
            success=True,
            secagg_id=secagg_id,
            request_id=request.request_id,
            msg="Secagg context is deleted.",
        )
