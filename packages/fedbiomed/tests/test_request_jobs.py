# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

"""Single-request jobs with a mocked transport and real federated messages."""

from unittest.mock import MagicMock, patch

import pytest
from fedbiomed.common.message import (
    ApprovalReply,
    ApprovalRequest,
    ErrorMessage,
    ListReply,
    ListRequest,
    PingReply,
    PingRequest,
    SearchReply,
    SearchRequest,
)
from fedbiomed.researcher.federated_workflows.jobs import (
    ListJob,
    PingJob,
    SearchJob,
    TrainingPlanApproveJob,
)
from fedbiomed.researcher.requests import DiscardOnTimeout, Requests
from testsupport.fake_training_plan import FakeTorchTrainingPlan2


@pytest.fixture
def requests():
    transport = MagicMock(spec=Requests)
    request = transport.send.return_value.__enter__.return_value
    request.replies.return_value = {}
    request.errors.return_value = {
        "failed": ErrorMessage(
            researcher_id="researcher",
            node_id="failed",
            node_name="Failed",
            errnum="FB300",
            extra_msg="request failed",
        )
    }
    return transport


@pytest.fixture
def job_args(requests):
    return {"researcher_id": "researcher", "requests": requests, "nodes": None}


def _assert_sent(requests, message_type, nodes):
    requests.send.assert_called_once()
    message, targets = requests.send.call_args.args
    assert isinstance(message, message_type)
    assert message.researcher_id == "researcher"
    assert targets == nodes
    (policy,) = requests.send.call_args.kwargs["policies"]
    assert isinstance(policy, DiscardOnTimeout)
    assert policy.timeout == 5
    return message


@pytest.mark.parametrize("nodes", [None, [], ["node-1"]])
@pytest.mark.parametrize(
    "job_type, message_type, expected",
    [
        (PingJob, PingRequest, []),
        (SearchJob, SearchRequest, {}),
        (ListJob, ListRequest, {}),
        (TrainingPlanApproveJob, ApprovalRequest, {}),
    ],
)
def test_job_targets_and_no_replies(
    requests, job_args, nodes, job_type, message_type, expected
):
    job_args["nodes"] = nodes
    if job_type is SearchJob:
        job_args["tags"] = []
    elif job_type is TrainingPlanApproveJob:
        job_args.update(training_plan=FakeTorchTrainingPlan2(), description="review")

    assert job_type(**job_args).execute() == expected
    _assert_sent(requests, message_type, nodes)


def test_ping_returns_only_responding_nodes(requests, job_args):
    request = requests.send.return_value.__enter__.return_value
    request.replies.return_value = {
        node: PingReply(researcher_id="researcher", node_id=node, node_name=node)
        for node in ("alice", "bob")
    }

    assert PingJob(**job_args).execute() == ["alice", "bob"]


@pytest.mark.parametrize("tags", [[], ["a", "b"]])
def test_search_omits_empty_results_and_reports_errors(requests, job_args, tags):
    datasets = [{"name": "dataset", "tags": ["a", "b"]}]
    request = requests.send.return_value.__enter__.return_value
    request.replies.return_value = {
        node: SearchReply(
            researcher_id="researcher",
            node_id=node,
            node_name=node,
            databases=data,
            count=len(data),
        )
        for node, data in [("alice", datasets), ("bob", [])]
    }

    with patch("fedbiomed.common.logger.logger.warning") as warning:
        result = SearchJob(tags=tags, **job_args).execute()

    assert result == {"alice": datasets}
    assert _assert_sent(requests, SearchRequest, None).tags == tags
    warning.assert_called_once()
    assert "failed" in warning.call_args.args[0]


@pytest.mark.parametrize("verbose", [True, False])
def test_list_keeps_empty_results_and_optionally_displays_them(
    requests, job_args, verbose
):
    datasets = {"alice": [{"name": "dataset"}], "bob": []}
    request = requests.send.return_value.__enter__.return_value
    request.replies.return_value = {
        node: ListReply(
            researcher_id="researcher",
            node_id=node,
            node_name=node,
            databases=data,
            count=len(data),
            success=True,
        )
        for node, data in datasets.items()
    }

    with patch("fedbiomed.common.logger.logger.info") as info:
        result = ListJob(verbose=verbose, **job_args).execute()

    assert result == datasets
    if verbose:
        assert "dataset" in info.call_args_list[0].args[0]
        assert "No data" in info.call_args_list[1].args[0]
    else:
        info.assert_not_called()


def test_approval_submits_original_source_and_returns_acknowledgements(
    requests, job_args
):
    plan = FakeTorchTrainingPlan2()
    request = requests.send.return_value.__enter__.return_value
    replies = {
        node: ApprovalReply(
            researcher_id="researcher",
            node_id=node,
            node_name=node,
            training_plan_id="tp-id" if success else None,
            success=success,
            status=0,
            message="response",
        )
        for node, success in [("alice", True), ("bob", False)]
    }
    request.replies.return_value = replies

    result = TrainingPlanApproveJob(plan, "review", **job_args).execute()

    message = _assert_sent(requests, ApprovalRequest, None)
    assert message.training_plan == plan.source()
    assert message.description == "review"
    assert result == {node: reply.get_dict() for node, reply in replies.items()}


@pytest.mark.parametrize("policies", [[], [DiscardOnTimeout(15)]])
def test_approval_honors_explicit_policies(requests, job_args, policies):
    job = TrainingPlanApproveJob(
        FakeTorchTrainingPlan2(), "review", policies=policies, **job_args
    )
    job.execute()
    assert requests.send.call_args.kwargs["policies"] == policies


@pytest.mark.parametrize("stage", ["save", "import", "minify"])
def test_approval_preparation_failure_sends_nothing(requests, job_args, stage):
    plan = FakeTorchTrainingPlan2()
    module = "fedbiomed.researcher.federated_workflows.jobs._training_plan_approval_job"
    failures = {
        "save": patch.object(plan, "save_code", side_effect=OSError),
        "import": patch(
            f"{module}.import_class_object_from_file", side_effect=ImportError
        ),
        "minify": patch(f"{module}.minify", side_effect=SyntaxError),
    }
    with failures[stage]:
        assert TrainingPlanApproveJob(plan, "review", **job_args).execute() == {}
    requests.send.assert_not_called()
