"""Preprocessing: the node runs one step of a preprocessing protocol (FedComBat)."""

import pytest
import torch

from fedbiomed.common.constants import HarmonizationStep, PreprocType
from fedbiomed.common.message import ErrorMessage, PreprocReply
from functional.node.harness import requests as rq
from functional.node.harness.data import write_fedcombat_csv
from functional.node.harness.node import data_path

COVARIATES = ["AGE", "SEX"]
PHENOTYPES = ["SCORE"]


@pytest.fixture
def fedcombat_data(tmp_path):
    path = data_path(str(tmp_path), "fedcombat.csv")
    return path, write_fedcombat_csv(path)


def _standardize_args(frame):
    """Global statistics the researcher sends for the first step."""
    return {
        "covariates": COVARIATES,
        "phenotypes": PHENOTYPES,
        "global_mean_covariates": torch.tensor(frame[COVARIATES].mean().values),
        "global_mean_phenotypes": torch.tensor(frame[PHENOTYPES].mean().values),
        "global_std_covariates": torch.tensor(frame[COVARIATES].std().values),
        "global_std_phenotypes": torch.tensor(frame[PHENOTYPES].std().values),
    }


def test_standardize_step_derives_a_dataset_on_the_node(
    node, researcher, fedcombat_data
):
    path, frame = fedcombat_data
    dataset_id = node.add_csv_dataset(path, ["fedcombat"])
    request = rq.preprocessing(
        dataset_id,
        PreprocType.FEDCOMBAT.value,
        HarmonizationStep.STANDARDIZE.value,
        _standardize_args(frame),
    )

    reply = researcher.ask(request, timeout=30)

    assert isinstance(reply, PreprocReply), reply
    assert reply.request_id == request.request_id
    assert reply.experiment_id == rq.EXPERIMENT_ID
    assert reply.node_id == node.get_node_id()
    assert reply.state_id is not None
    derived_id = reply.preproc_output["standardized_dataset"]["dataset_id"]
    derived = node.get_dataset(derived_id, scope="dynamic")
    assert derived is not None
    assert derived["dataset_id"] != dataset_id


def _preprocessing_error(researcher, request):
    reply = researcher.ask(request, timeout=30)
    assert isinstance(reply, ErrorMessage), reply
    assert reply.request_id == request.request_id
    assert reply.researcher_id == rq.RESEARCHER_ID
    assert reply.errnum == "FB326"
    return reply


def test_unknown_preprocessing_type_is_an_error(node, researcher, fedcombat_data):
    path, frame = fedcombat_data
    dataset_id = node.add_csv_dataset(path, ["fedcombat"])

    _preprocessing_error(
        researcher,
        rq.preprocessing(dataset_id, 99, HarmonizationStep.STANDARDIZE.value, {}),
    )


def test_unknown_dataset_is_an_error(node, researcher, fedcombat_data):
    _, frame = fedcombat_data

    _preprocessing_error(
        researcher,
        rq.preprocessing(
            "dataset_does-not-exist",
            PreprocType.FEDCOMBAT.value,
            HarmonizationStep.STANDARDIZE.value,
            _standardize_args(frame),
        ),
    )


def test_node_forbidding_preprocessing_refuses_it(
    start_node, researcher, fedcombat_data
):
    node = start_node(allow_preproc=False)
    path, frame = fedcombat_data
    dataset_id = node.add_csv_dataset(path, ["fedcombat"])

    reply = _preprocessing_error(
        researcher,
        rq.preprocessing(
            dataset_id,
            PreprocType.FEDCOMBAT.value,
            HarmonizationStep.STANDARDIZE.value,
            _standardize_args(frame),
        ),
    )

    assert "not allowed" in reply.extra_msg.lower()
