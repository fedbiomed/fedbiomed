# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

"""Tests for the request payload schemas."""

import pytest
from fedbiomed_federation_server import _schemas as schemas
from pydantic import ValidationError

DATASETS = {"node-A": "dataset-42", "node-B": "dataset-17"}
PLAN = {"training_plan": "class MyPlan:\n    pass\n", "training_plan_class": "MyPlan"}
FEDCOMBAT = {"type": "fedcombat", "covariates": ["age"], "phenotypes": ["volume"]}

# Each dataset-based payload, with its other fields as `model_dump` returns them.
SELECTION_PAYLOADS = [
    (
        schemas.ExperimentPayload,
        {
            **PLAN,
            "model_args": {},
            "training_args": {},
            "aggregator": {"name": "FedAverage"},
        },
    ),
    (schemas.FederatedAnalyticsPayload, {"stats": ["mean"]}),
]


def experiment(**fields):
    return {**PLAN, "dataset_ids": DATASETS, **fields}


def analytics(**fields):
    return {"dataset_ids": DATASETS, **fields}


def assert_round_trips(model, body):
    payload = model.model_validate(body)
    assert payload.model_dump(exclude_none=True) == body
    assert model.model_validate_json(payload.model_dump_json()) == payload


@pytest.mark.parametrize(
    "model, body",
    [
        (schemas.NodeSelectionPayload, {"nodes": ["node-A"]}),
        (schemas.DatasetListPayload, {"nodes": ["node-A"]}),
        (schemas.DatasetSearchPayload, {"tags": ["#demo"], "nodes": ["node-A"]}),
        (
            schemas.TrainingPlanApprovalPayload,
            {"training_plan": "plan-1", "description": "Example plan"},
        ),
        (
            schemas.TrainingPlanStatusPayload,
            {"training_plan": "plan-1", "nodes": ["node-B"]},
        ),
    ],
)
def test_inline_payload_accepts_valid_body(model, body):
    assert_round_trips(model, body)


@pytest.mark.parametrize(
    "model, body",
    [
        (schemas.DatasetListPayload, {"nodes": []}),
        (schemas.DatasetListPayload, {"tags": ["#demo"]}),
        (schemas.TrainingPlanApprovalPayload, {"training_plan": "plan-1"}),
        (schemas.TrainingPlanApprovalPayload, {"description": "Example plan"}),
        (
            schemas.TrainingPlanApprovalPayload,
            {"training_plan": " ", "description": "Example plan"},
        ),
        (schemas.TrainingPlanStatusPayload, {}),
        (schemas.TrainingPlanStatusPayload, {"training_plan": 1}),
        (
            schemas.TrainingPlanStatusPayload,
            {"training_plan": "plan-1", "nodes": "node-A"},
        ),
    ],
)
def test_inline_payload_rejects_invalid_body(model, body):
    with pytest.raises(ValidationError):
        model.model_validate(body)


@pytest.mark.parametrize("model, fields", SELECTION_PAYLOADS)
@pytest.mark.parametrize(
    "selection",
    [
        {"dataset_ids": DATASETS},
        {"tags": ["#demo"]},
        {"tags": ["#demo"], "nodes": ["node-A"]},
    ],
)
def test_dataset_selection_by_ids_or_tags(model, fields, selection):
    assert_round_trips(model, {**fields, **selection})


@pytest.mark.parametrize("model, fields", SELECTION_PAYLOADS)
@pytest.mark.parametrize(
    "selection",
    [
        {},
        {"nodes": ["node-A"]},
        {"dataset_ids": DATASETS, "tags": ["#demo"]},
        {"dataset_ids": DATASETS, "nodes": ["node-A"]},
        {"tags": []},
        {"tags": ["#demo"], "nodes": []},
        {"dataset_ids": {}},
        {"dataset_ids": ["dataset-42"]},
        {"dataset_ids": {"": "dataset-42"}},
        {"dataset_ids": {"node-A": "  "}},
        {"dataset_ids": {"node-A": 42}},
        {"dataset_ids": DATASETS, "state_id": "state-1"},
        {"dataset_ids": DATASETS, "state_id": {"node-A": "state-1"}},
    ],
)
def test_dataset_selection_rejects_ambiguous_or_invalid(model, fields, selection):
    with pytest.raises(ValidationError):
        model.model_validate({**fields, **selection})


def test_minimal_experiment_uses_defaults():
    payload = schemas.ExperimentPayload.model_validate(experiment())
    assert payload.aggregator == schemas.FedAverageSpec()
    assert payload.training_args == {}
    assert payload.model_args == {}
    assert payload.round_limit is None
    assert payload.secagg is payload.agg_optimizer is payload.preprocessing is None


def test_full_experiment_round_trips():
    body = experiment(
        model_args={"in_features": 3},
        training_args={
            "epochs": 2,
            "optimizer_args": {"lr": 0.01},
            "test_ratio": 0.2,
            "test_metric": "ACCURACY",
        },
        random_seed=42,
        round_limit=10,
        aggregator={"name": "Scaffold", "server_lr": 0.5},
        agg_optimizer={
            "lr": 1.0,
            "decay": 0.0,
            "modules": [{"name": "adam", "config": {"beta_1": 0.9}}],
            "regularizers": [],
        },
        secagg={"scheme": "JOYE_LIBERT", "clipping_range": 100},
        preprocessing={
            **FEDCOMBAT,
            "training_args": {"epochs": 1},
            "model_args": {},
            "rounds": 5,
            "standardize_result": True,
        },
    )
    assert_round_trips(schemas.ExperimentPayload, body)


def test_training_args_are_kept_as_sent():
    payload = schemas.ExperimentPayload.model_validate(
        experiment(training_args={"test_metric": "ACCURACY"})
    )
    assert payload.training_args == {"test_metric": "ACCURACY"}


@pytest.mark.parametrize(
    "fields",
    [
        {"training_args": {"epochs": -1}},
        {"training_args": {"unknown": 1}},
        {"training_args": {"test_metric": "NOPE"}},
        {"training_plan": " "},
        {"training_plan_class": "My Plan"},
        {"training_plan_class": "1Plan"},
        {"random_seed": -1},
        {"random_seed": 2**32},
        {"round_limit": 0},
        {"aggregator": {}},
        {"aggregator": {"name": "FedProx"}},
        {"aggregator": {"name": "Scaffold", "server_lr": 0.0}},
        {"agg_optimizer": {"decay": 0.1}},
        {"agg_optimizer": {"lr": 0}},
        {"agg_optimizer": {"lr": 1.0, "modules": [["adam", {}]]}},
        {"secagg": {"scheme": "SHAMIR"}},
        {"secagg": {"clipping_range": 0}},
        {"preprocessing": {**FEDCOMBAT, "type": "combat"}},
        {"preprocessing": {**FEDCOMBAT, "covariates": []}},
        {"preprocessing": {**FEDCOMBAT, "covariates": ["age", 1]}},
        {"preprocessing": {**FEDCOMBAT, "rounds": 0}},
        {"preprocessing": {**FEDCOMBAT, "training_args": {"epochs": -1}}},
        {"tensorboard": True},
        {"experimentation_folder": "my-run"},
    ],
)
def test_experiment_rejects_invalid_field(fields):
    with pytest.raises(ValidationError):
        schemas.ExperimentPayload.model_validate(experiment(**fields))


@pytest.mark.parametrize("body", [{}, {"rounds": 3}, {"rounds": 3, "increase": True}])
def test_training_run_accepts_valid_body(body):
    schemas.TrainingRunPayload.model_validate(body)


@pytest.mark.parametrize(
    "body", [{"rounds": 0}, {"rounds": "3"}, {"increase": 1}, {"round_limit": 3}]
)
def test_training_run_rejects_invalid_body(body):
    with pytest.raises(ValidationError):
        schemas.TrainingRunPayload.model_validate(body)


@pytest.mark.parametrize(
    "fields",
    [
        {"stats": ["mean"]},
        {"stats": ["count", "variance", "std"], "dataset_schema": ["age"]},
        {"stats": ["mean"], "dataset_schema": "age"},
        {"stats": ["mean"], "dataset_schema": [{"image": ["pixels"]}]},
        {"stats_args": {"age": {"quantile": {"q": 0.5}}}},
        {"stats": ["sum"], "secagg": {"scheme": "LOM"}},
    ],
)
def test_analytics_accepts_named_or_structured_stats(fields):
    assert_round_trips(schemas.FederatedAnalyticsPayload, analytics(**fields))


@pytest.mark.parametrize(
    "fields",
    [
        {},
        {"stats": []},
        {"stats": ["median"]},
        {"stats_args": {}},
        {"stats": ["mean"], "stats_args": {"age": {"mean": {}}}},
        {"stats_args": {"age": {"mean": {}}}, "dataset_schema": ["age"]},
        {"stats": ["mean"], "secagg": {"scheme": "LOM", "clipping_range": 10}},
    ],
)
def test_analytics_rejects_invalid_stats(fields):
    with pytest.raises(ValidationError):
        schemas.FederatedAnalyticsPayload.model_validate(analytics(**fields))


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
