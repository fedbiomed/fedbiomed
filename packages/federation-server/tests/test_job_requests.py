# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

"""Tests for request payloads and the job discriminator."""

import pytest
from fedbiomed_federation_server import _schemas as schemas
from pydantic import TypeAdapter, ValidationError

ADAPTER = TypeAdapter(schemas.JobRequest)
DATASETS = {"node-A": "dataset-42", "node-B": "dataset-17"}


@pytest.mark.parametrize(
    "kind, payload, request_type, payload_type",
    [
        ("ping", {}, schemas.PingJobRequest, schemas.PingPayload),
        (
            "list",
            {"nodes": ["node-A"]},
            schemas.ListJobRequest,
            schemas.DatasetListPayload,
        ),
        (
            "search",
            {"tags": ["#demo"], "nodes": ["node-A"]},
            schemas.SearchJobRequest,
            schemas.DatasetSearchPayload,
        ),
        (
            "training_plan_approval",
            {"training_plan": "plan-1", "description": "Example plan"},
            schemas.ApprovalJobRequest,
            schemas.TrainingPlanApprovalPayload,
        ),
        (
            "training_plan_status",
            {"training_plan": "plan-1", "nodes": ["node-B"]},
            schemas.StatusJobRequest,
            schemas.TrainingPlanStatusPayload,
        ),
        (
            "analytics",
            {"dataset_ids": DATASETS},
            schemas.AnalyticsJobRequest,
            schemas.FederatedAnalyticsPayload,
        ),
        (
            "preprocessing",
            {"dataset_ids": DATASETS},
            schemas.PreprocessingJobRequest,
            schemas.PreprocessingPayload,
        ),
        (
            "training",
            {"dataset_ids": DATASETS},
            schemas.TrainingJobRequest,
            schemas.FederatedTrainingPayload,
        ),
    ],
)
def test_job_kind_selects_request_and_payload(
    kind, payload, request_type, payload_type
):
    body = {"kind": kind, "payload": payload}
    job = ADAPTER.validate_python(body)

    assert isinstance(job, request_type)
    assert isinstance(job.payload, payload_type)
    assert job.model_dump(exclude_none=True) == body
    assert ADAPTER.validate_json(job.model_dump_json()) == job


@pytest.mark.parametrize("kind", ["analytics", "preprocessing", "training"])
def test_optional_state_id_for_selected_datasets(kind):
    payload = {"dataset_ids": DATASETS, "state_id": "state-1"}
    job = ADAPTER.validate_python({"kind": kind, "payload": payload})
    assert job.payload.state_id == "state-1"
    assert job.payload.dataset_ids == DATASETS


@pytest.mark.parametrize(
    "body",
    [
        {"payload": {}},
        {"kind": "ping"},
        {"kind": "unknown", "payload": {}},
        {"kind": "ping", "payload": {}, "nodes": ["node-A"]},
        {"kind": "ping", "payload": {"nodes": ["node-A"]}},
        {"kind": "list", "payload": {"tags": ["#demo"]}},
        {"kind": "training_plan_approval", "payload": {"training_plan": "plan-1"}},
        {"kind": "training_plan_status", "payload": {}},
        {"kind": "training", "payload": {"tags": ["#demo"]}},
        {"kind": "preprocessing", "payload": {"selection": {"dataset_ids": DATASETS}}},
        {"kind": "analytics", "payload": {"dataset_ids": DATASETS, "nodes": ["A"]}},
    ],
)
def test_rejects_missing_or_mismatched_job_fields(body):
    with pytest.raises(ValidationError):
        ADAPTER.validate_python(body)


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"dataset_ids": {}},
        {"dataset_ids": ["dataset-42"]},
        {"dataset_ids": {"": "dataset-42"}},
        {"dataset_ids": {"node-A": "  "}},
        {"dataset_ids": {"node-A": 42}},
        {"dataset_ids": DATASETS, "state_id": ""},
        {"dataset_ids": DATASETS, "state_id": {"node-A": "state-1"}},
        {"dataset_ids": DATASETS, "state_ids": ["state-1"]},
    ],
)
def test_rejects_invalid_dataset_and_state_ids(payload):
    with pytest.raises(ValidationError):
        schemas.FederatedTrainingPayload.model_validate(payload)


def test_empty_search_payload_defaults_to_no_tag_or_node_filters():
    payload = schemas.DatasetSearchPayload.model_validate({})
    assert payload.tags == []
    assert payload.nodes is None


@pytest.mark.parametrize(
    "body",
    [
        {"kind": "search", "payload": {"tags": ["#demo"]}},
        {"node_ids": ["node-A"]},
        {"nodes": []},
        {"nodes": [" "]},
        {"tags": "#demo"},
        {"tags": [""]},
    ],
)
def test_direct_search_rejects_invalid_filters_instead_of_broadening_scope(body):
    with pytest.raises(ValidationError):
        schemas.DatasetSearchPayload.model_validate(body)
