# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

"""Request and payload schemas for the federation server's researcher API.

A job request adds a (job) kind field to select the corresponding payload model.
"""

from typing import Annotated, Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Field

_NonBlank: TypeAlias = Annotated[str, Field(pattern=r"\S")]
"""A string containing at least one non-whitespace character."""

_DatasetIds: TypeAlias = Annotated[
    dict[_NonBlank, _NonBlank],
    Field(min_length=1, description="One dataset ID per participating node ID."),
]
"""A non-empty mapping of node IDs to dataset IDs.

The keys identify the participating nodes, while the values identify
the dataset selected on each node.
"""


class _RequestModel(BaseModel):
    """Reject unknown fields and implicit type conversions on all request bodies."""

    model_config = ConfigDict(extra="forbid", strict=True)


###### Request payloads


class PingPayload(_RequestModel):
    """Ping all online nodes with an empty payload."""


class NodeSelectionPayload(_RequestModel):
    """Omit the node filter to query all known nodes."""

    nodes: Annotated[list[_NonBlank], Field(min_length=1)] | None = None


class DatasetListPayload(NodeSelectionPayload):
    """List datasets on the selected nodes."""


class DatasetSearchPayload(NodeSelectionPayload):
    """Match datasets carrying all requested tags. An empty list matches all.

    Tags commonly start with a hash, so the direct search route accepts
    them in the request body to avoid URL escaping.
    """

    tags: list[_NonBlank] = Field(default_factory=list)


class TrainingPlanApprovalPayload(NodeSelectionPayload):
    """Submit a training plan for approval on the selected nodes."""

    training_plan: _NonBlank
    description: _NonBlank


class TrainingPlanStatusPayload(NodeSelectionPayload):
    """Check a training plan's approval status on the selected nodes."""

    training_plan: _NonBlank


class FederatedAnalyticsPayload(_RequestModel):
    """Run analytics on datasets already identified by the researcher."""

    dataset_ids: _DatasetIds
    state_id: _NonBlank | None = None


class PreprocessingPayload(_RequestModel):
    """Preprocess one selected dataset per node."""

    dataset_ids: _DatasetIds
    state_id: _NonBlank | None = None


class FederatedTrainingPayload(_RequestModel):
    """Train on one selected dataset per node."""

    dataset_ids: _DatasetIds
    state_id: _NonBlank | None = None


###### Job requests


class PingJobRequest(_RequestModel):
    kind: Literal["ping"]
    payload: PingPayload


class ListJobRequest(_RequestModel):
    kind: Literal["list"]
    payload: DatasetListPayload


class SearchJobRequest(_RequestModel):
    kind: Literal["search"]
    payload: DatasetSearchPayload


class ApprovalJobRequest(_RequestModel):
    kind: Literal["training_plan_approval"]
    payload: TrainingPlanApprovalPayload


class StatusJobRequest(_RequestModel):
    kind: Literal["training_plan_status"]
    payload: TrainingPlanStatusPayload


class AnalyticsJobRequest(_RequestModel):
    kind: Literal["analytics"]
    payload: FederatedAnalyticsPayload


class PreprocessingJobRequest(_RequestModel):
    kind: Literal["preprocessing"]
    payload: PreprocessingPayload


class TrainingJobRequest(_RequestModel):
    kind: Literal["training"]
    payload: FederatedTrainingPayload


JobRequest: TypeAlias = Annotated[
    PingJobRequest
    | ListJobRequest
    | SearchJobRequest
    | ApprovalJobRequest
    | StatusJobRequest
    | AnalyticsJobRequest
    | PreprocessingJobRequest
    | TrainingJobRequest,
    Field(discriminator="kind"),
]


###### Server and node status responses


class TransportStatus(BaseModel):
    """State of the gRPC endpoint the nodes connect to.

    Attributes:
        host: Address the gRPC server is bound to.
        port: Port the gRPC server is bound to.
        ready: Whether the gRPC server accepts connections from the nodes.
    """

    host: str
    port: int
    ready: bool


class HealthStatus(BaseModel):
    """Liveness of the researcher server.

    Attributes:
        status: `ok` once the API answers, whatever the state of the transport.
        researcher_id: Unique ID of the researcher component being served.
        version: Fed-BioMed version of the running server.
        transport: State of the gRPC endpoint.
    """

    status: str
    researcher_id: str
    version: str
    transport: TransportStatus


class NodeInfo(BaseModel):
    """A node known to the transport layer.

    Attributes:
        node_id: Unique ID of the node.
        status: Activity of the node, one of `ACTIVE`, `WAITING` or `DISCONNECTED`.
    """

    node_id: str
    status: str
