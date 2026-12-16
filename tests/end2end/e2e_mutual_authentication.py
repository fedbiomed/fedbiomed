"""
Mutual authentication set up with `certificate-dev-setup`: the certificates each
component registers, requests answered under it, and a registration deleted while
the nodes run.
"""

from types import SimpleNamespace

import pytest
from fedbiomed.common.certificate_manager import CertificateManager
from fedbiomed.node.node_pm import NodeConnectionStateManager
from fedbiomed.researcher.federated_workflows import Experiment
from helpers import (
    add_dataset_to_node,
    certificate_dev_setup,
    clear_experiment_data,
    generate_controlled_analytics_dataset,
    researcher_requests,
)

TAG = "#e2e-mutual-authentication"


def _registered(config):
    """Component ids registered in the certificate registry of a component."""
    certificate_manager = CertificateManager(
        db_path=config.getpath("default", "db"),
        component_type=config.COMPONENT_TYPE,
    )
    return sorted(d["component_id"] for d in certificate_manager.list())


@pytest.fixture(scope="module")
def nodes(federation, e2e_workspace):
    """Two running nodes, each holding half of a CSV dataset, under mutual
    authentication."""
    with federation.nodes(2) as (node_1, node_2):
        paths = generate_controlled_analytics_dataset()
        for node, path in zip((node_1, node_2), paths, strict=True):
            add_dataset_to_node(
                node,
                {
                    "name": "Mutual authentication CSV",
                    "description": "Dataset read under mutual authentication",
                    "tags": TAG,
                    "data_type": "csv",
                    "path": path,
                },
            )

        certificate_dev_setup(e2e_workspace, enable_mutual_authentication=True)
        federation.start((node_1, node_2))
        ids = [node.get("default", "id") for node in (node_1, node_2)]
        researcher_requests(ids)
        yield SimpleNamespace(node_1=node_1, node_2=node_2, ids=ids)


def test_each_component_registers_the_certificates_it_trusts(federation, nodes):
    researcher_id = federation.researcher.get("default", "id")

    assert _registered(federation.researcher) == sorted(nodes.ids)
    assert _registered(nodes.node_1) == [researcher_id]
    assert _registered(nodes.node_2) == [researcher_id]


def test_nodes_answer_under_mutual_authentication(nodes):
    """The researcher reads its registry at each request, each node pins the
    researcher certificate from its own."""
    exp = Experiment(tags=[TAG])
    try:
        assert sorted(exp.training_data().node_ids()) == sorted(nodes.ids)
        assert exp.analytics.count() == {"A": 200, "B": 200}

        # Checked before the researcher server stops, while the nodes are connected
        for node in (nodes.node_1, nodes.node_2):
            connection = NodeConnectionStateManager(node).get_connection_state()
            assert connection.state == "connected"
            assert connection.mtls and connection.identity_verified
    finally:
        clear_experiment_data(exp)


def test_deleted_registration_refuses_the_node_without_restart(federation, nodes):
    requests = researcher_requests(nodes.ids)

    CertificateManager(
        db_path=federation.researcher.getpath("default", "db"),
        component_type=federation.researcher.COMPONENT_TYPE,
    ).delete(component_id=nodes.ids[1])

    assert list(requests.list()) == [nodes.ids[0]]
