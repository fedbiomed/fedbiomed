"""Multi-step exchanges between the researcher, the operator and the node."""

from typing import Type

from fedbiomed.common.training_plans import BaseTrainingPlan

from . import requests as rq
from .node import RunningNode
from .researcher import FakeResearcher


def approve(
    node: RunningNode, researcher: FakeResearcher, tp_cls: Type[BaseTrainingPlan]
) -> str:
    """Submits a training plan for approval, then approves it as the operator.

    Args:
        node: Node to approve the plan on.
        researcher: Transport the plan is submitted through.
        tp_cls: Training plan class.

    Returns:
        ID of the approved training plan.
    """
    reply = researcher.ask(rq.approval(rq.source_of(tp_cls)))
    assert reply.success, reply
    node.approve_training_plan(reply.training_plan_id)
    return reply.training_plan_id
