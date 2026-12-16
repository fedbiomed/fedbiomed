from unittest.mock import MagicMock

import pytest
from fedbiomed.common.constants import SecaggElementTypes
from fedbiomed.common.exceptions import FedbiomedError, FedbiomedSecaggError
from fedbiomed.common.message import AdditiveSSharingReply, ErrorMessage, KeyReply
from fedbiomed.common.secagg import DHKey, DHKeyAgreement
from fedbiomed.common.secagg_manager import SecaggDhManager
from fedbiomed.common.synchro import EventWaitExchange
from fedbiomed.node.requests import NodeToNodeRouter
from fedbiomed.node.secagg import SecaggDHSetup, SecaggServkeySetup, SecaggSetup
from fedbiomed.transport.controller import GrpcController

_SECAGG_ID = "my secagg"
_EXPERIMENT_ID = "my_experiment_id"


@pytest.fixture
def args(node_db_path):
    """Arguments of a node's setup, its transport mocked."""
    return {
        "db": node_db_path,
        "node_id": "test-node-id",
        "node_name": "test-node-name",
        "researcher_id": "my-researcher",
        "secagg_id": _SECAGG_ID,
        "experiment_id": _EXPERIMENT_ID,
        "parties": ["my-researcher", "node2", "node3", "node4"],
        "grpc_client": MagicMock(spec=GrpcController),
        "pending_requests": MagicMock(spec=EventWaitExchange),
        "controller_data": MagicMock(spec=EventWaitExchange),
        "n2n_router": MagicMock(spec=NodeToNodeRouter),
    }


@pytest.fixture
def send_nodes(mocker):
    return mocker.patch("fedbiomed.node.secagg._secagg_setups.send_nodes")


@pytest.mark.parametrize(
    "user_key, splits, other_shares",
    [
        (5432, (1234, 4321, 1122), (1234, 4321, 4321)),
        (1111, (1111, 2222), (3333, 5555)),
        (1012, (1234, 5678, 3214, 1111, 1023), (9021, 1022, 4521, 7690, 3213)),
    ],
)
def test_servkey_share_sums_the_shares_of_the_parties(
    args, send_nodes, mocker, user_key, splits, other_shares
):
    """The share is the user key, minus the splits sent, plus the splits received."""
    nodes = [f"node{i}" for i in range(len(other_shares))]
    args["parties"] = ["my-researcher", *nodes]
    replies = [
        AdditiveSSharingReply(node_id=n, dest_node_id="node1", secagg_id="s", share=s)
        for n, s in zip(nodes, other_shares, strict=True)
    ]
    send_nodes.return_value = True, replies
    mocker.patch(
        "fedbiomed.common.secagg._additive_ss.secrets.randbelow", side_effect=splits
    )
    mocker.patch(
        "fedbiomed.node.secagg._secagg_setups.random.SystemRandom.getrandbits",
        return_value=user_key,
    )

    reply = SecaggServkeySetup(**args).setup()

    assert reply.success
    assert reply.share == user_key - sum(splits) + sum(other_shares)


def test_servkey_setup_failing_exchange_replies_an_error(args):
    args["n2n_router"].format_outgoing_overlay.return_value = (b"o", b"s", b"n")
    args["pending_requests"].wait.side_effect = FedbiomedError

    assert isinstance(SecaggServkeySetup(**args).setup(), ErrorMessage)


def test_dh_setup_publishes_its_key_and_stores_the_shared_keys(args, send_nodes):
    """Each stored key is the one its peer derives from the published key."""
    peer_keys = {node_id: DHKey() for node_id in args["parties"][1:]}
    replies = [
        KeyReply(
            node_id=node_id,
            dest_node_id=node_id,
            secagg_id=_SECAGG_ID,
            public_key=key.export_public_key(),
        )
        for node_id, key in peer_keys.items()
    ]
    send_nodes.return_value = True, replies

    reply = SecaggDHSetup(**args).setup()

    assert reply.success
    args["controller_data"].event.assert_called_once()
    secagg_id, published = args["controller_data"].event.call_args.args
    assert secagg_id == _SECAGG_ID
    stored = SecaggDhManager(args["db"]).get(_SECAGG_ID, _EXPERIMENT_ID)
    assert stored["parties"] == args["parties"]
    assert stored["context"] == {
        node_id: DHKeyAgreement(node_id, key, _SECAGG_ID.encode()).agree(
            args["node_id"], published["public_key"]
        )
        for node_id, key in peer_keys.items()
    }


@pytest.mark.parametrize(
    "element, setup_class",
    [
        (SecaggElementTypes.SERVER_KEY, SecaggServkeySetup),
        (SecaggElementTypes.DIFFIE_HELLMAN, SecaggDHSetup),
    ],
)
def test_element_type_selects_its_setup(args, element, setup_class):
    setup = SecaggSetup(element=element.value, **args)()

    assert isinstance(setup, setup_class)
    assert setup.element == element
    assert (setup.researcher_id, setup.secagg_id, setup.experiment_id) == (
        "my-researcher",
        _SECAGG_ID,
        _EXPERIMENT_ID,
    )


@pytest.mark.parametrize(
    "invalid",
    [{"element": 12}, {"parties": []}, {"researcher_id": None}],
    ids=["unknown element type", "no parties", "no researcher"],
)
def test_setup_refused(args, invalid):
    args = {**args, "element": SecaggElementTypes.SERVER_KEY.value, **invalid}

    with pytest.raises(FedbiomedSecaggError):
        SecaggSetup(**args)()
