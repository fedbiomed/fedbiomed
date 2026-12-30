# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

"""Request and response schemas of the federation server's researcher API.

Each payload model is the body of one route. Short requests are answered inline,
while long-running work is submitted as a job. Values the server derives itself
(IDs, dataset metadata, per-round state) are never part of a request.
"""

import copy
from typing import Annotated, Any, Literal, TypeAlias

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

from fedbiomed.common.constants import Stats
from fedbiomed.common.exceptions import FedbiomedError
from fedbiomed.common.training_args import TrainingArgs

_NonBlank: TypeAlias = Annotated[str, Field(pattern=r"\S")]
"""A string containing at least one non-whitespace character."""

_Identifier: TypeAlias = Annotated[str, Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")]
"""A Python class name."""

_DatasetIds: TypeAlias = Annotated[
    dict[_NonBlank, _NonBlank],
    Field(min_length=1, description="One dataset ID per participating node ID."),
]
"""A non-empty mapping of node IDs to dataset IDs.

The keys identify the participating nodes, while the values identify
the dataset selected on each node.
"""

_Columns: TypeAlias = (
    Annotated[list[_NonBlank], Field(min_length=1)]
    | Annotated[list[Annotated[int, Field(ge=0)]], Field(min_length=1)]
)
"""Dataset columns, all by name or all by index."""


def _validate_training_args(value: dict[str, Any]) -> dict[str, Any]:
    """Check training arguments against the scheme `Experiment` uses.

    The dict is kept as sent: the server builds `TrainingArgs` itself.
    """
    try:
        TrainingArgs(copy.deepcopy(value), only_required=False)
    except FedbiomedError as e:
        raise ValueError(str(e)) from e
    return value


_TrainingArgs: TypeAlias = Annotated[
    dict[str, Any], AfterValidator(_validate_training_args)
]

_ANALYTICS_STATS = frozenset({s.value for s in Stats} | {"variance", "std"})
"""Names `FederatedAnalytics.fetch_stats` accepts: node primitives and two-pass stats."""


def _validate_stat_names(value: list[str]) -> list[str]:
    """Reject statistics the analytics workflow cannot request."""
    unknown = sorted(set(value) - _ANALYTICS_STATS)
    if unknown:
        raise ValueError(
            f"Unknown statistics {unknown}, expected some of {sorted(_ANALYTICS_STATS)}"
        )
    return value


class _RequestModel(BaseModel):
    """Reject unknown fields and implicit type conversions on all request bodies."""

    model_config = ConfigDict(extra="forbid", strict=True)


class NodeSelectionPayload(_RequestModel):
    """Omit the node filter to query all known nodes."""

    # Constraint kept outside the union, or FastAPI reads `?nodes=` as a string.
    nodes: list[_NonBlank] | None = Field(default=None, min_length=1)


class DatasetListPayload(NodeSelectionPayload):
    """List datasets on the selected nodes."""


class DatasetSearchPayload(NodeSelectionPayload):
    """Match datasets carrying all requested tags. An empty list matches all.

    Tags commonly start with a hash, so the search route accepts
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


class AnalyticsSecaggSpec(_RequestModel):
    """Secure aggregation for analytics, whose clipping range is fixed."""

    scheme: Literal["LOM", "JOYE_LIBERT"] = "LOM"


class SecaggSpec(AnalyticsSecaggSpec):
    """Secure aggregation for training. Omit `clipping_range` for the node default."""

    clipping_range: int | None = Field(default=None, gt=0)


class FedAverageSpec(_RequestModel):
    """Federated averaging, weighted by the nodes' sample counts."""

    name: Literal["FedAverage"] = "FedAverage"


class ScaffoldSpec(_RequestModel):
    """SCAFFOLD aggregation."""

    name: Literal["Scaffold"]
    server_lr: float = Field(default=1.0, gt=0)


AggregatorSpec: TypeAlias = Annotated[
    FedAverageSpec | ScaffoldSpec, Field(discriminator="name")
]


class OptiModuleSpec(_RequestModel):
    """A declearn optimizer plug-in or regularizer, by registered name."""

    name: _NonBlank
    config: dict[str, Any] = Field(default_factory=dict)


class OptimizerSpec(_RequestModel):
    """Researcher-side optimizer refining the aggregated updates."""

    lr: float = Field(gt=0)
    decay: float = Field(default=0.0, ge=0)
    modules: list[OptiModuleSpec] = Field(default_factory=list)
    regularizers: list[OptiModuleSpec] = Field(default_factory=list)


class FedCombatSpec(_RequestModel):
    """Fed-ComBat harmonization, run before the first training round.

    `rounds`, `training_args` and `model_args` configure the harmonization
    model; omitted, Fed-ComBat uses its own defaults.
    """

    type: Literal["fedcombat"]
    covariates: _Columns
    phenotypes: _Columns
    training_args: _TrainingArgs | None = None
    model_args: dict[str, Any] | None = None
    rounds: int | None = Field(default=None, ge=1)
    standardize_result: bool = False


class _DatasetSelectionPayload(_RequestModel):
    """Select one dataset per node, by ID or by tags the server searches for."""

    dataset_ids: _DatasetIds | None = None
    tags: list[_NonBlank] | None = Field(default=None, min_length=1)
    nodes: list[_NonBlank] | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def check_dataset_selection(self) -> "_DatasetSelectionPayload":
        """Require one way of selecting datasets."""
        if (self.dataset_ids is None) == (self.tags is None):
            raise ValueError("Give exactly one of `dataset_ids` or `tags`")
        if self.nodes is not None and self.tags is None:
            raise ValueError(
                "`nodes` only filters a tag search: the keys of `dataset_ids` "
                "already select the nodes"
            )
        return self


class ExperimentPayload(_DatasetSelectionPayload):
    """Define a federated training experiment. Its runs are started separately."""

    training_plan: _NonBlank
    training_plan_class: _Identifier
    model_args: dict[str, Any] = Field(default_factory=dict)
    training_args: _TrainingArgs = Field(default_factory=dict)
    random_seed: int | None = Field(default=None, ge=0, lt=2**32)
    round_limit: int | None = Field(default=None, ge=1)
    aggregator: AggregatorSpec = Field(default_factory=FedAverageSpec)
    agg_optimizer: OptimizerSpec | None = None
    secagg: SecaggSpec | None = None
    preprocessing: FedCombatSpec | None = None


class TrainingRunPayload(_RequestModel):
    """Run more rounds of an experiment, as `Experiment.run()` does.

    Omitting `rounds` runs the rounds left before the experiment's `round_limit`.
    """

    rounds: int | None = Field(default=None, ge=1)
    increase: bool = False


class FederatedAnalyticsPayload(_DatasetSelectionPayload):
    """Compute statistics, either by name or from structured `stats_args`."""

    stats: (
        Annotated[list[str], Field(min_length=1), AfterValidator(_validate_stat_names)]
        | None
    ) = None
    dataset_schema: str | list[str | dict[str, Any]] | None = None
    stats_args: dict[str, Any] | None = Field(default=None, min_length=1)
    secagg: AnalyticsSecaggSpec | None = None

    @model_validator(mode="after")
    def check_analytics_mode(self) -> "FederatedAnalyticsPayload":
        """Require one way of naming the statistics."""
        if (self.stats is None) == (self.stats_args is None):
            raise ValueError("Give exactly one of `stats` or `stats_args`")
        if self.dataset_schema is not None and self.stats is None:
            raise ValueError("`stats_args` carries its own schema selection")
        return self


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
