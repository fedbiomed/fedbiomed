"""Fixtures of the node functional tests.

Every test gets its own node component, database and transport. The only part of
the node replaced is its gRPC transport, by a `FakeResearcher`.
"""

import os
from types import SimpleNamespace

import pytest

from functional.node.harness import gate
from functional.node.harness.data import write_regression_csv
from functional.node.harness.flows import approve
from functional.node.harness.node import RunningNode, data_path
from functional.node.harness.peer import FakePeer
from functional.node.harness.researcher import FakeResearcher
from functional.node.harness.training_plans import TinyRegressionTP

CSV_TAGS = ["functional", "csv"]

NODE_CONFIG_PREFIXES = (
    "FBM_DEFAULT_",
    "FBM_SECURITY_",
    "FBM_CERTIFICATE_",
    "FBM_AUTHENTICATION_",
    "FBM_SYSLOG_",
)


@pytest.fixture
def researcher():
    """The researcher end of the node transport."""
    return FakeResearcher()


@pytest.fixture
def start_node(tmp_path, monkeypatch, researcher):
    """Starts a node with given security settings; one node per test.

    The teardown fails the test if the node's message handler raised or its task
    loop stopped, since both are node failures a reply alone does not show.
    """
    monkeypatch.setattr("fedbiomed.node.node.GrpcController", researcher.bind)
    started = []

    def _start(**security) -> RunningNode:
        # Config reads environment overrides both at creation and on later lookups.
        for key in list(os.environ):
            if key.startswith(NODE_CONFIG_PREFIXES) or key in {
                "FBM_RESEARCHER_IP",
                "FBM_RESEARCHER_PORT",
                "FBM_DEBUG",
            }:
                monkeypatch.delenv(key)

        running = RunningNode(
            str(tmp_path / "node"), researcher, security=security or None
        )
        started.append(running)
        return running

    yield _start

    gate.open_all()
    problems = [problem for running in started for problem in running.problems()]
    for running in started:
        running.stop()
    assert not problems, "\n".join(problems)


@pytest.fixture
def node(start_node):
    """A node with the default security settings (training plan approval on)."""
    return start_node()


@pytest.fixture
def regression_data(tmp_path):
    """A regression CSV and its contents."""
    path = data_path(str(tmp_path), "regression.csv")
    return SimpleNamespace(path=path, frame=write_regression_csv(path))


@pytest.fixture
def csv_dataset(node, regression_data):
    """The regression CSV, registered on the node."""
    return SimpleNamespace(
        dataset_id=node.add_csv_dataset(regression_data.path, CSV_TAGS),
        frame=regression_data.frame,
    )


@pytest.fixture
def approved_tp(node, researcher):
    """`TinyRegressionTP`, approved on the node."""
    approve(node, researcher, TinyRegressionTP)
    return TinyRegressionTP


PEER_ID = "NODE_functional-peer"


@pytest.fixture
def peer(tmp_path, node, researcher):
    """A scripted remote node, reached through the researcher relay."""
    fake = FakePeer(PEER_ID, str(tmp_path / "peer.db"), researcher)
    yield fake
    fake.close()


@pytest.fixture
def short_n2n_timeout(monkeypatch):
    """Shortens the wait for other nodes' replies, for tests where none comes."""
    monkeypatch.setattr(
        "fedbiomed.node.requests._send_nodes.TIMEOUT_NODE_TO_NODE_REQUEST", 1
    )
