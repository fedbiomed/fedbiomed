# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

"""Base classes of the node jobs, and what they need from the running node."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

from fedbiomed.common.constants import ErrorNumbers
from fedbiomed.common.exceptions import FedbiomedError
from fedbiomed.common.jobs import Job, JobContext
from fedbiomed.common.logger import logger
from fedbiomed.common.message import ErrorMessage, Message, RequestReply
from fedbiomed.common.synchro import EventWaitExchange
from fedbiomed.node.dataset_manager import DatasetManager

if TYPE_CHECKING:
    from fedbiomed.node.node import NodeContext
    from fedbiomed.node.requests import NodeToNodeRouter
    from fedbiomed.transport.controller import GrpcController

LONG = "long"
IMMEDIATE = "immediate"

# Request fields copied to a job's listing summary
_DESCRIBED = ("dataset_id", "round", "secagg_id", "training_plan_class")


class _InternalJobError(FedbiomedError):
    """Internal error raised during job execution on node."""


@dataclass(frozen=True)
class NodeJobDeps:
    """What node jobs need from the running node."""

    context: "NodeContext"
    node_id: str
    node_name: str
    node_args: dict
    n2n_router: "NodeToNodeRouter"
    grpc_client: "GrpcController"
    pending_requests: EventWaitExchange
    controller_data: EventWaitExchange


class _NodeJob(Job):
    """A node job: the request is a `Message`, the result is its reply."""

    queue = LONG

    def __init__(self, request: RequestReply, node_id: str, node_name: str) -> None:
        """Initialize.

        Args:
            request: Request the job answers.
            node_id: Node id.
            node_name: Node name.
        """
        self._request = request
        self._node_id = node_id
        self._node_name = node_name
        self._researcher_id = request.researcher_id
        self._request_id = request.request_id

    @classmethod
    def decode(cls, payload: dict) -> Message:
        return Message.from_dict(payload)

    @classmethod
    def describe(cls, request: Message) -> Optional[dict]:
        meta = {
            k: getattr(request, k)
            for k in _DESCRIBED
            if getattr(request, k, None) is not None
        }
        return meta or None

    @classmethod
    def create(
        cls, ctx: JobContext, request: RequestReply, deps: NodeJobDeps
    ) -> "_NodeJob":
        return cls(request, deps.node_id, deps.node_name)

    def error_of(self, reply: Message) -> Optional[str]:
        if isinstance(reply, ErrorMessage):
            return reply.extra_msg or reply.errnum or "Error"
        if getattr(reply, "success", True) is False:
            return getattr(reply, "msg", None) or "Request failed"
        return None

    def encode_result(self, reply: Message) -> dict:
        return reply.to_dict()

    def _error(self, errnum: ErrorNumbers, extra_msg: str) -> ErrorMessage:
        """Error reply to the job's request."""
        return ErrorMessage(
            request_id=self._request_id,
            researcher_id=self._researcher_id,
            node_id=self._node_id,
            node_name=self._node_name,
            errnum=errnum.name,
            extra_msg=extra_msg,
        )


class _DatasetJob(_NodeJob):
    """A node job on one of the node's datasets."""

    def __init__(
        self,
        root_dir: str,
        dataset_manager: DatasetManager,
        node_id: str,
        node_name: str,
        request: RequestReply,
    ) -> None:
        """Constructor of the class

        Args:
            root_dir: Root fedbiomed directory where node instance files will be stored.
            dataset_manager: DatasetManager instance to retrieve datasets
            node_id: Node id
            node_name: Node name (Hospital name)
            request: Message object containing all information about the task
        """
        super().__init__(request, node_id, node_name)
        self._dir = root_dir
        self._dataset_manager = dataset_manager
        self._dataset_id = request.dataset_id
        self._message = request.__class__.__name__

    def _build_error_msg(
        self, msg: str, errnum: ErrorNumbers = ErrorNumbers.FB313
    ) -> ErrorMessage:
        """Build error message for job failure.

        Args:
            msg: Readable description of the failure, sent to the researcher.
            errnum: Error number; the message carries its code, e.g. `FB325`, as
                the node's other error messages do.

        Returns:
            The error message replying to the job's request.
        """
        logger.security_event(
            operation="job_finished_error",
            status="failed",
            researcher_id=self._researcher_id,
            dataset_id=self._dataset_id,
            request_id=self._request_id,
        )
        return self._error(errnum, msg)
