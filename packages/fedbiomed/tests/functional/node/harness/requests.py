"""Requests as the researcher builds them, each with its own `request_id`."""

import uuid
from typing import Any, Dict, List, Optional, Type

from fedbiomed.common.constants import REQUEST_PREFIX
from fedbiomed.common.message import (
    AdditiveSSSetupRequest,
    ApprovalRequest,
    FARequest,
    ListRequest,
    PingRequest,
    PreprocRequest,
    SearchRequest,
    SecaggDeleteRequest,
    SecaggRequest,
    TrainingPlanStatusRequest,
    TrainRequest,
)
from fedbiomed.common.training_args import TrainingArgs
from fedbiomed.common.training_plans import BaseTrainingPlan

RESEARCHER_ID = "researcher-functional"
EXPERIMENT_ID = "experiment-functional"
EXPERIMENT_SEED = 42

# Small enough for a round to take well under a second
TRAINING_ARGS: Dict[str, Any] = {
    "epochs": 1,
    "loader_args": {"batch_size": 10},
    "optimizer_args": {"lr": 0.01},
    "log_interval": 1,
}


def request_id() -> str:
    """A new request id, in the researcher's format."""
    return REQUEST_PREFIX + str(uuid.uuid4())


def ping() -> PingRequest:
    return PingRequest(researcher_id=RESEARCHER_ID, request_id=request_id())


def search(tags: List[str]) -> SearchRequest:
    return SearchRequest(
        researcher_id=RESEARCHER_ID, tags=tags, request_id=request_id()
    )


def list_datasets() -> ListRequest:
    return ListRequest(researcher_id=RESEARCHER_ID, request_id=request_id())


def approval(source: str, description: str = "functional plan") -> ApprovalRequest:
    return ApprovalRequest(
        researcher_id=RESEARCHER_ID,
        description=description,
        training_plan=source,
        request_id=request_id(),
    )


def training_plan_status(source: str) -> TrainingPlanStatusRequest:
    return TrainingPlanStatusRequest(
        researcher_id=RESEARCHER_ID,
        experiment_id=EXPERIMENT_ID,
        training_plan=source,
        request_id=request_id(),
    )


def researcher_training_plan(
    tp_cls: Type[BaseTrainingPlan],
    model_args: Optional[Dict[str, Any]] = None,
    training_args: Optional[Dict[str, Any]] = None,
) -> BaseTrainingPlan:
    """The training plan as the researcher instantiates it before a round."""
    training_plan = tp_cls()
    training_plan.post_init(
        model_args or {},
        TrainingArgs(training_args or TRAINING_ARGS, only_required=False),
    )
    return training_plan


def source_of(tp_cls: Type[BaseTrainingPlan]) -> str:
    """Source code the researcher sends for a training plan class."""
    return researcher_training_plan(tp_cls).source()


def train(
    tp_cls: Type[BaseTrainingPlan],
    dataset_id: str,
    *,
    model_args: Optional[Dict[str, Any]] = None,
    training_args: Optional[Dict[str, Any]] = None,
    state_id: Optional[str] = None,
    round_: int = 1,
    training: bool = True,
    experiment_id: str = EXPERIMENT_ID,
    training_plan_class: Optional[str] = None,
) -> TrainRequest:
    """A train request, built as `TrainingJob.execute` builds it."""
    training_args = training_args or TRAINING_ARGS
    training_plan = researcher_training_plan(tp_cls, model_args, training_args)
    ta = TrainingArgs(training_args, only_required=False)
    return TrainRequest(
        researcher_id=RESEARCHER_ID,
        experiment_id=experiment_id,
        random_seed=EXPERIMENT_SEED,
        training_args=ta.dict(),
        training=training,
        model_args=model_args or {},
        round=round_,
        training_plan=training_plan.source(),
        training_plan_class=training_plan_class or tp_cls.__name__,
        params=training_plan.get_model_params(
            exclude_buffers=not ta.dict()["share_persistent_buffers"]
        ),
        secagg_arguments=None,
        aggregator_args={},
        optim_aux_var=None,
        dataset_id=dataset_id,
        state_id=state_id,
        request_id=request_id(),
    )


def analytics(
    dataset_id: str, stats: List[str], experiment_id: str = EXPERIMENT_ID
) -> FARequest:
    return FARequest(
        researcher_id=RESEARCHER_ID,
        experiment_id=experiment_id,
        dataset_id=dataset_id,
        fa_id=f"fa-{uuid.uuid4()}",
        stats=stats,
        stats_args={},
        request_id=request_id(),
    )


def preprocessing(
    dataset_id: str,
    preproc_type: int,
    preproc_step: int,
    preproc_args: Dict[str, Any],
    state_id: Optional[str] = None,
) -> PreprocRequest:
    return PreprocRequest(
        researcher_id=RESEARCHER_ID,
        experiment_id=EXPERIMENT_ID,
        dataset_id=dataset_id,
        preproc_id=f"preproc-{uuid.uuid4()}",
        preproc_type=preproc_type,
        preproc_step=preproc_step,
        preproc_args=preproc_args,
        state_id=state_id,
        request_id=request_id(),
    )


def secagg_setup(
    element: int, secagg_id: str, parties: List[str], additive: bool = False
) -> SecaggRequest:
    cls = AdditiveSSSetupRequest if additive else SecaggRequest
    return cls(
        researcher_id=RESEARCHER_ID,
        secagg_id=secagg_id,
        element=element,
        experiment_id=EXPERIMENT_ID,
        parties=parties,
        request_id=request_id(),
    )


def secagg_delete(element: int, secagg_id: str) -> SecaggDeleteRequest:
    return SecaggDeleteRequest(
        researcher_id=RESEARCHER_ID,
        secagg_id=secagg_id,
        element=element,
        experiment_id=EXPERIMENT_ID,
        request_id=request_id(),
    )
