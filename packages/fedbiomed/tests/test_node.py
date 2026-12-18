import configparser
import os
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import ANY, MagicMock

import pytest
from fedbiomed.common.certificate_manager import (
    CERT_PURPOSE_CLIENT,
    CERT_PURPOSE_SERVER,
    CertificateManager,
)
from fedbiomed.common.constants import (
    ErrorNumbers,
    Stats,
    __messaging_protocol_version__,
)
from fedbiomed.common.db import get_database
from fedbiomed.common.db_entries import CertificateEntry
from fedbiomed.common.exceptions import (
    FedbiomedCertificateError,
    FedbiomedCommunicationError,
    FedbiomedError,
    FedbiomedSecaggError,
)
from fedbiomed.common.message import (
    ErrorMessage,
    FARequest,
    ListRequest,
    Message,
    PingReply,
    PingRequest,
    PreprocRequest,
    SearchRequest,
    SecaggDeleteReply,
    SecaggDeleteRequest,
    SecaggRequest,
    TrainingPlanStatusRequest,
    TrainRequest,
)
from fedbiomed.node.config import NodeConfig
from fedbiomed.node.node import (
    CertificateDiagnostic,
    DiagnosticSeverity,
    Node,
    NodeContext,
    certificate_diagnostics,
)
from fedbiomed.node.round import Round
from fedbiomed.transport.client import ClientStatus

#############################################################

train_request = TrainRequest(
    researcher_id="researcher-id",
    experiment_id="experiment-1",
    training_plan="x",
    dataset_id="dataset_id_1234",
    training_args={},
    model_args={},
    training=True,
    training_plan_class="MyTrainingPlan",
    aggregator_args={},
    state_id=None,
    params={"x": 1},
    round=1,
    random_seed=42,
)

secagg_request = SecaggRequest(
    researcher_id="r1",
    experiment_id="experiment-id",
    secagg_id="secagg-id",
    parties=["n1", "n2"],
    element=0,
)

ping_request = PingRequest(researcher_id="researcher_id")

list_request = ListRequest(researcher_id="researcher-id")

search_request = SearchRequest(researcher_id="researcher-id", tags=["data"])

tp_status_request = TrainingPlanStatusRequest(
    researcher_id="researcher-id",
    experiment_id="experiment-id",
    training_plan="class MM:;pass",
)

secagg_delete_request = SecaggDeleteRequest(
    request_id="request-delete",
    researcher_id="researcher_id_1234",
    secagg_id="my_test_secagg_id",
    element=0,
    experiment_id="a_dummy_experiment_id",
)

fa_request = FARequest(
    researcher_id="researcher-id",
    experiment_id="experiment-id",
    dataset_id="dataset-id",
    fa_id="fa-id",
    stats=[Stats.MEAN.value],
    stats_args={},
)

preproc_request = PreprocRequest(
    researcher_id="researcher-id_123",
    experiment_id="experiment-id_456",
    dataset_id="dataset-id_789",
    preproc_id="preproc-id_abc",
    preproc_type=1,
    preproc_step=5,
    preproc_args={"dummy_arg": 42},
    state_id="my_state_id_xyz",
)

database_val = [
    {
        "database_id": "1234",
        "path": "/path/to/my/dataset",
        "name": "test_dataset",
    }
]
database_list = [
    {
        "database_id": "1234",
        "path": "/path/to/my/dataset",
        "name": "test_dataset1",
    },
    {
        "database_id": "5678",
        "path": "/path/to/another/dataset",
        "name": "test_dataset2",
    },
]

database_id = {
    "database_id": "1234",
    "path": "/path/to/my/dataset",
    "name": "test_dataset1",
}


@pytest.fixture
def node_env(mocker, tmp_path, node_db_path):
    """Node instance with transport, queue and manager dependencies patched."""
    mocker.patch(
        "fedbiomed.transport.controller.GrpcController.__init__",
        autospec=True,
        return_value=None,
    )
    grpc_send = mocker.patch(
        "fedbiomed.transport.controller.GrpcController.send", autospec=True
    )
    mocker.patch(
        "fedbiomed.common.tasks_queue.TasksQueue.__init__",
        autospec=True,
        return_value=None,
    )
    mocker.patch("fedbiomed.node.node.EventWaitExchange", autospec=True)
    mocker.patch("fedbiomed.node.node.NodeToNodeRouter", autospec=True)
    dataset_manager = mocker.patch("fedbiomed.node.node.DatasetManager", autospec=True)
    model_manager = MagicMock()
    mocker.patch(
        "fedbiomed.node.node.TrainingPlanSecurityManager",
        autospec=True,
        return_value=model_manager,
    )

    datasets = dataset_manager.return_value
    datasets.search_by_tags = MagicMock(return_value=database_val)
    datasets.list_my_datasets = MagicMock(return_value=database_list)
    datasets.obfuscate_private_information.side_effect = lambda x: x
    datasets.get_dataset = MagicMock(return_value=database_id)

    node_config = NodeConfig(str(tmp_path))
    cfg = configparser.ConfigParser()
    cfg["default"] = {
        "id": "test-id",
        "name": "test-name",
        "db": node_db_path,
    }
    cfg["researcher"] = {"ip": "test", "port": "5151"}
    cfg["security"] = {
        "training_plan_approval": "True",
        "allow_preproc": "True",
        "allow_federated_analytics": "True",
        "minimum_samples": "0",
        "secure_aggregation": "False",
        "force_secure_aggregation": "False",
    }
    node_config._cfg = cfg

    return SimpleNamespace(
        node=Node(node_config),
        node_config=node_config,
        grpc_send=grpc_send,
        model_manager=model_manager,
    )


@pytest.fixture
def mtls_node_env(mocker, node_env, tmp_path):
    """node_env with mutual authentication enabled and a real node keypair.

    The keypair is generated rather than mocked because the node checks its own
    certificate before it connects, and a placeholder string reads as unusable.
    """
    key_file, pem_file = CertificateManager.generate_self_signed_ssl_certificate(
        certificate_folder=str(tmp_path),
        certificate_name="node",
        component_id="test-id",
        purpose=CERT_PURPOSE_CLIENT,
    )
    certificate_manager = mocker.patch("fedbiomed.node.node.CertificateManager")
    node_env.node.config._cfg["authentication"] = {"mutual_authentication": "True"}
    node_env.node.config._cfg["certificate"] = {
        "private_key": key_file,
        "public_key": pem_file,
    }
    node_env.certificate_manager = certificate_manager
    node_env.researcher_certificate = _researcher_certificate(tmp_path, "test")
    return node_env


def _researcher_certificate(tmp_path, host):
    """A researcher certificate naming `host`, as a registered one would."""
    folder = tmp_path / f"researcher-{host}"
    folder.mkdir()
    _, pem_file = CertificateManager.generate_self_signed_ssl_certificate(
        certificate_folder=str(folder),
        certificate_name="researcher",
        component_id="researcher-id",
        purpose=CERT_PURPOSE_SERVER,
        san=[host],
    )
    with open(pem_file) as file:
        return file.read()


def test_node_researcher_credentials_without_mutual_authentication(node_env):
    """Off by default: the node attaches no identity and pins nothing."""
    credentials = node_env.node._researcher_credentials()

    assert not credentials.mtls
    assert credentials.node_identity is None
    assert credentials.certificate is None
    assert (credentials.host, credentials.port) == ("test", "5151")


def test_node_researcher_credentials_mtls(mtls_node_env):
    """Under mutual authentication the node loads its identity and pins the cert."""
    researcher_certificate = mtls_node_env.researcher_certificate
    mtls_node_env.certificate_manager.return_value.list.return_value = [
        {"component_id": "researcher-id", "certificate": researcher_certificate}
    ]

    credentials = mtls_node_env.node._researcher_credentials()

    assert credentials.mtls
    assert b"BEGIN RSA PRIVATE KEY" in credentials.node_identity.private_key
    assert b"BEGIN CERTIFICATE" in credentials.node_identity.certificate_chain
    assert credentials.certificate == researcher_certificate.encode("utf-8")
    # The node private key must not leak through the credentials repr.
    assert "BEGIN RSA PRIVATE KEY" not in repr(credentials)


def test_node_researcher_credentials_mtls_missing_researcher_cert(mtls_node_env):
    """Mutual authentication on but no registered researcher certificate is a hard
    error."""
    mtls_node_env.certificate_manager.return_value.list.return_value = []

    with pytest.raises(FedbiomedCertificateError):
        mtls_node_env.node._researcher_credentials()


def test_node_researcher_credentials_mtls_ambiguous_researcher_cert(mtls_node_env):
    """Several registered certificates make the one to pin ambiguous."""
    researcher_certificate = mtls_node_env.researcher_certificate
    mtls_node_env.certificate_manager.return_value.list.return_value = [
        {"component_id": "researcher-1", "certificate": researcher_certificate},
        {"component_id": "researcher-2", "certificate": researcher_certificate},
    ]

    with pytest.raises(FedbiomedCertificateError) as exc_info:
        mtls_node_env.node._researcher_credentials()

    assert "ambiguous" in str(exc_info.value)


def test_node_researcher_credentials_mtls_missing_node_cert(mtls_node_env):
    """A missing node key or certificate stops the node before it connects."""
    mtls_node_env.certificate_manager.return_value.list.return_value = [
        {
            "component_id": "researcher-id",
            "certificate": mtls_node_env.researcher_certificate,
        }
    ]
    os.remove(mtls_node_env.node.config.getpath("certificate", "private_key"))

    with pytest.raises(FedbiomedCertificateError) as exc_info:
        mtls_node_env.node._researcher_credentials()

    assert "private key is missing" in str(exc_info.value)


def test_node_researcher_credentials_mtls_unreadable_node_cert(mocker, mtls_node_env):
    """An unreadable node certificate surfaces as FedbiomedCertificateError."""
    mtls_node_env.certificate_manager.return_value.list.return_value = [
        {
            "component_id": "researcher-id",
            "certificate": mtls_node_env.researcher_certificate,
        }
    ]
    mocker.patch(
        "fedbiomed.node.node.read_file", side_effect=FedbiomedError("cannot read file")
    )

    with pytest.raises(FedbiomedCertificateError):
        mtls_node_env.node._researcher_credentials()


def test_node_forwards_connection_state_recorder(mocker, node_env):
    """The node hands the connection-state recorder to the transport."""
    on_connection_state = MagicMock()
    grpc_init = mocker.patch(
        "fedbiomed.transport.controller.GrpcController.__init__", return_value=None
    )

    Node(node_env.node_config, on_connection_state=on_connection_state)

    assert grpc_init.call_args.kwargs["on_connection_state"] is on_connection_state


def test_node_records_certificate_refusal_to_start(mocker, node_env):
    """A certificate error stopping the node is recorded as its connection state."""
    on_connection_state = MagicMock()
    mocker.patch.object(
        Node,
        "_researcher_credentials",
        side_effect=FedbiomedCertificateError("FB619: no researcher certificate"),
    )

    with pytest.raises(FedbiomedCertificateError):
        Node(node_env.node_config, on_connection_state=on_connection_state)

    reported = on_connection_state.call_args.kwargs
    assert reported["state"] is ClientStatus.FAILED
    assert reported["operation"] == "mtls_startup_refused"
    assert reported["mtls"] is True
    assert reported["identity_verified"] is False
    assert (reported["host"], reported["port"]) == ("test", "5151")
    assert "FB619" in reported["reason"]


@pytest.fixture
def task_queue_add(mocker):
    return mocker.patch("fedbiomed.common.tasks_queue.TasksQueue.add")


def test_node_add_task_normal_case_scenario(task_queue_add, node_env):
    """Tests add_task method (in the normal case scenario)"""

    node_env.node.add_task(train_request)
    task_queue_add.assert_called_once_with(train_request)


@pytest.mark.parametrize("request_", [train_request, secagg_request])
def test_node_on_message_normal_case_scenario_train_secagg_reply(
    task_queue_add, node_env, request_
):
    """Tests `on_message` method (normal case scenario), with train/secagg command"""
    message = request_.to_dict()

    # action
    node_env.node.on_message(message)

    # checks
    task_queue_add.assert_called_once_with(Message.from_dict(message))


def test_node_on_message_normal_case_scenario_ping(node_env):
    """Tests `on_message` method (normal case scenario), with ping command"""

    # action
    node_env.node.on_message(ping_request.to_dict())
    node_env.grpc_send.assert_called_once()


def test_node_on_message_train_logs_request_lifecycle(mocker, task_queue_add, node_env):
    """Tests that train requests emit the new structured debug logs."""
    # Own id: expecting it via the same getattr would compare None to None.
    request = replace(train_request, request_id="request-1")
    logger_debug = mocker.patch("fedbiomed.node.node.logger.debug")

    node_env.node.on_message(request.to_dict())

    task_queue_add.assert_called_once()

    debug_calls = logger_debug.call_args_list
    assert any(
        call.args[0]
        == "Received researcher message type=%s req=%s researcher=%s experiment=%s dataset=%s round=%s"
        and call.args[1:]
        == (
            "TrainRequest",
            "request-1",
            request.researcher_id,
            request.experiment_id,
            request.dataset_id,
            request.round,
        )
        for call in debug_calls
    )
    assert any(
        call.args[0] == "Queueing node task type=%s req=%s experiment=%s"
        and call.args[1:] == ("TrainRequest", "request-1", request.experiment_id)
        for call in debug_calls
    )


def test_node_on_message_normal_case_scenario_secagg_delete(mocker, node_env):
    """A successful deletion confirms the requested context to the researcher."""
    secagg_manager_factory = mocker.patch(
        "fedbiomed.node.node.SecaggManager", autospec=True
    )
    manager = secagg_manager_factory.return_value.return_value
    manager.remove.return_value = True

    node_env.node.on_message(secagg_delete_request.to_dict())

    manager.remove.assert_called_once_with(
        secagg_id=secagg_delete_request.secagg_id,
        experiment_id=secagg_delete_request.experiment_id,
    )
    node_env.grpc_send.assert_called_once()
    reply = node_env.grpc_send.call_args.args[1]
    assert isinstance(reply, SecaggDeleteReply)
    assert reply.success
    assert reply.researcher_id == secagg_delete_request.researcher_id
    assert reply.request_id == secagg_delete_request.request_id
    assert reply.secagg_id == secagg_delete_request.secagg_id


def test_node_on_message_normal_case_scenario_search(node_env):
    """Tests `on_message` method (normal case scenario), with search command"""
    # action
    node_env.node.on_message(search_request.to_dict())
    node_env.grpc_send.assert_called_once()


def test_node_on_message_normal_case_scenario_list(node_env):
    """Tests `on_message` method (normal case scenario), with list command"""

    # action
    node_env.node.on_message(list_request.to_dict())
    node_env.grpc_send.assert_called_once()


def test_node_on_message_normal_case_scenario_model_status(node_env):
    """Tests normal case scenario, if command is equals to 'training-plan-status"""

    node_env.node.on_message(tp_status_request.to_dict())
    node_env.model_manager.reply_training_plan_status_request.assert_called_once_with(
        tp_status_request
    )


def test_node_on_message_unknown_command(node_env):
    """Tests Exception is handled if command is not a known command
    (in `on_message` method)"""
    ping_reply = PingReply(researcher_id="r1", node_id="n1", node_name="n1_name")

    # action
    node_env.node.on_message(ping_reply.to_dict())
    error = node_env.grpc_send.call_args.args[1]
    assert isinstance(error, ErrorMessage)


def test_node_on_message_fail_msg_not_deserializable(node_env):
    """Tests case where a error raised (because unable to deserialize message)"""
    # Not desearializable
    ping_msg = {"researcher_id": "re1", "request_id": "1234"}

    node_env.node.on_message(ping_msg)

    error = node_env.grpc_send.call_args.args[1]
    assert isinstance(error, ErrorMessage)


@pytest.fixture
def round_class(mocker):
    """The `Round` class the node builds, mocked, with no history monitor set up."""
    mocker.patch(
        "fedbiomed.node.history_monitor.HistoryMonitor.__init__",
        spec=True,
        return_value=None,
    )
    round_class = mocker.patch("fedbiomed.node.node.Round", autospec=True)
    round_class.return_value.initialize_arguments.return_value = None
    return round_class


def test_node_parser_task_train_create_round(round_class, node_env):
    """Tests if rounds are created accordingly - running normal case scenario
    (in `parser_task_train` method)"""
    round_ = node_env.node.parser_task_train(train_request)

    assert isinstance(round_, Round)
    round_class.assert_called_once()


def test_node_parser_task_train_no_dataset_found(mocker, node_env):
    """Tests parser_task_train method, case where no dataset has been found"""
    mocker.patch(
        "fedbiomed.node.history_monitor.HistoryMonitor.__init__", return_value=None
    )
    mocker.patch("fedbiomed.node.round.Round.__init__", return_value=None)
    node_env.node.dataset_manager = MagicMock()
    node_env.node.dataset_manager.get_dataset.return_value = None
    logger_error = mocker.patch("fedbiomed.node.node.logger.error")

    node_env.node.parser_task_train(train_request)

    messages = [call.args[0] for call in logger_error.call_args_list]
    assert any(ErrorNumbers.FB313.value in m for m in messages)
    error = node_env.grpc_send.call_args.args[1]
    assert isinstance(error, ErrorMessage)


def test_node_parser_task_train_initialize_arguments_failure_returns_none_and_sends_error(
    mocker, round_class, node_env
):
    """If Round.initialize_arguments raises, parser_task_train must send an error and return None."""
    round_class.return_value.initialize_arguments.side_effect = Exception(
        "init-args-boom"
    )
    logger_error = mocker.patch("fedbiomed.node.node.logger.error")
    logger_debug = mocker.patch("fedbiomed.node.node.logger.debug")

    round_ = node_env.node.parser_task_train(train_request)

    assert round_ is None
    assert logger_error.called
    assert logger_debug.called

    error = node_env.grpc_send.call_args.args[1]
    assert isinstance(error, ErrorMessage)


@pytest.mark.parametrize(
    "secagg_arguments,round_",
    [
        (
            {
                "secagg_servkey_id": None,
                "secagg_random": None,
                "secagg_clipping_range": None,
            },
            1,
        ),
        (None, 0),
    ],
)
def test_node_parser_task_train_maps_request_to_round_arguments(
    round_class, node_env, secagg_arguments, round_
):
    """A train request is mapped field by field onto the Round constructor,
    with and without secagg arguments."""

    request_dict = {
        "protocol_version": str(__messaging_protocol_version__),
        "model_args": {"lr": 0.1},
        "training_args": {"some_value": 1234},
        "training_plan": "TP",
        "training_plan_class": "my_test_training_plan",
        "params": {"x": 0},
        "experiment_id": "experiment_id_1234",
        "state_id": None,
        "secagg_arguments": secagg_arguments,
        "round": round_,
        "random_seed": 42,
        "researcher_id": "researcher_id_1234",
        "dataset_id": "dataset_id_1234",
        "training": True,
        "aggregator_args": {},
        "optim_aux_var": None,
    }

    node_env.node.parser_task_train(TrainRequest(**request_dict))

    round_class.assert_called_once_with(
        root_dir=node_env.node_config.root,
        db=node_env.node_config.get("default", "db"),
        node_id=node_env.node_config.get("default", "id"),
        node_name=node_env.node_config.get("default", "name"),
        training_plan=request_dict["training_plan"],
        training_plan_class=request_dict["training_plan_class"],
        model_kwargs=request_dict["model_args"],
        training_kwargs=request_dict["training_args"],
        training=True,
        dataset_entry=database_id,
        params=request_dict["params"],
        experiment_id=request_dict["experiment_id"],
        researcher_id=request_dict["researcher_id"],
        history_monitor=ANY,
        aggregator_args=None,
        node_args={},
        tp_security_manager=ANY,
        random_seed=request_dict["random_seed"],
        round_number=round_,
        dlp_and_loading_block_metadata=None,
        aux_vars=request_dict["optim_aux_var"],
    )


@pytest.fixture
def task_queue(mocker):
    """The node's task queue, mocked."""
    return SimpleNamespace(
        get=mocker.patch("fedbiomed.common.tasks_queue.TasksQueue.get"),
        task_done=mocker.patch("fedbiomed.common.tasks_queue.TasksQueue.task_done"),
    )


def test_node_task_manager_exception_raised_task_queue(task_queue, node_env):
    """Simulates an Exception (SystemError) triggered by `tasks_queue.get`"""
    task_queue.get.side_effect = SystemError("mimicking an exception")

    with pytest.raises(SystemError):
        node_env.node.task_manager()


def test_node_task_manager_secagg_exception_raised_task_done(
    mocker, task_queue, node_env
):
    """Tests if an Exception (SystemExit) is triggered when calling
    `TasksQueue.task_done` method for secagg message"""
    task_queue.get.return_value = {
        "protocol_version": "99.99",
        "researcher_id": "my_test_researcher",
        "secagg_id": "my_test_secagg",
        "element": 33,
        "experiment_id": "my_experiment",
        "parties": [],
    }
    mocker.patch("fedbiomed.node.node.Node._task_secagg", return_value=None)
    task_queue.task_done.side_effect = SystemExit(
        "Mimicking an exception happening in `TasksQueue.task_done` method"
    )

    with pytest.raises(SystemExit):
        node_env.node.task_manager()

    # No reply is sent when task_done aborts the loop
    assert node_env.grpc_send.call_count == 0


def test_node_start_messaging_normal_case_scenario(mocker, node_env):
    """Tests `start_messaging` method (normal_case_scenario)"""
    msg_start = mocker.patch("fedbiomed.transport.controller.GrpcController.start")

    node_env.node.start_messaging(True)

    msg_start.assert_called_once_with(True)


def test_node_send_error_logs_debug_context(mocker, node_env):
    """Error dispatch logs context without waiting on the gRPC event loop."""

    errnum = ErrorNumbers.FB100
    extra_msg = "this is a test_send_error"
    researcher_id = "researcher_id_1224"
    logger_debug = mocker.patch("fedbiomed.node.node.logger.debug")
    logger_error = mocker.patch("fedbiomed.node.node.logger.error")
    is_connected = mocker.patch(
        "fedbiomed.transport.controller.GrpcController.is_connected", autospec=True
    )

    node_env.node.send_error(errnum, extra_msg, researcher_id)

    is_connected.assert_not_called()
    node_env.grpc_send.assert_called_once()
    logger_error.assert_called_once()

    debug_calls = logger_debug.call_args_list
    assert any(
        call.args[0]
        == "Preparing error reply errnum=%s req=%s researcher=%s broadcast=%s destination=%s:%s msg_len=%d"
        and call.args[1:]
        == (
            errnum.name,
            None,
            researcher_id,
            False,
            "test",
            "5151",
            len(extra_msg),
        )
        and call.kwargs.get("stack_info") is True
        for call in debug_calls
    )
    assert any(
        call.args[0]
        == "Error reply dispatched errnum=%s req=%s researcher=%s broadcast=%s"
        and call.args[1:] == (errnum.name, None, researcher_id, False)
        for call in debug_calls
    )


def test_node_send_error_handles_unavailable_transport(mocker, node_env):
    """A failed error dispatch is logged without escaping the message handler."""
    node_env.grpc_send.side_effect = FedbiomedCommunicationError("transport stopped")
    logger_error = mocker.patch("fedbiomed.node.node.logger.error")

    node_env.node.send_error(
        errnum=ErrorNumbers.FB321,
        researcher_id=secagg_delete_request.researcher_id,
        request_id=secagg_delete_request.request_id,
    )

    node_env.grpc_send.assert_called_once()
    assert "Cannot send error message" in logger_error.call_args.args[0]


def test_node_task_secagg(mocker, node_env):
    """A successful setup sends the reply back, tagged with the request id."""
    secagg_setup = mocker.patch("fedbiomed.node.node.SecaggSetup")
    setup = MagicMock()
    secagg_setup.return_value.return_value = setup
    reply = setup.setup.return_value

    node_env.node._task_secagg(secagg_request)

    assert node_env.grpc_send.call_args.args[1] is reply
    assert reply.request_id == secagg_request.request_id


def test_node_task_secagg_setup_failure_replies_with_an_error(mocker, node_env):
    secagg_setup = mocker.patch("fedbiomed.node.node.SecaggSetup")
    secagg_setup.return_value.return_value.setup.side_effect = Exception

    node_env.node._task_secagg(secagg_request)

    error = node_env.grpc_send.call_args.args[1]
    assert isinstance(error, ErrorMessage)


@pytest.mark.parametrize(
    "element, removal",
    [
        pytest.param(0, False, id="missing"),
        pytest.param(0, FedbiomedSecaggError("context mismatch"), id="incompatible"),
        pytest.param(0, FedbiomedError("private database detail"), id="database"),
        pytest.param(99, None, id="invalid_element"),
    ],
)
def test_node_on_message_secagg_delete_failure(mocker, node_env, element, removal):
    """All deletion failures return the same safe error with the request ID."""
    request = replace(secagg_delete_request, element=element)
    # An invalid element fails in the factory before it opens a database.
    if removal is not None:
        secagg_manager_factory = mocker.patch(
            "fedbiomed.node.node.SecaggManager", autospec=True
        )
        manager = secagg_manager_factory.return_value.return_value
        manager.remove.side_effect = [removal]

    node_env.node.on_message(request.to_dict())

    node_env.grpc_send.assert_called_once()
    error = node_env.grpc_send.call_args.args[1]
    assert isinstance(error, ErrorMessage)
    assert error.errnum == ErrorNumbers.FB321.name
    assert error.request_id == request.request_id
    assert error.researcher_id == request.researcher_id
    assert error.extra_msg == "Could not delete the secure aggregation context."


def test_node_on_message_fa_request(mocker, node_env):
    """Tests `on_message` method with FARequest"""
    mock_add_task = mocker.patch.object(node_env.node, "add_task")

    node_env.node.on_message(fa_request.to_dict())

    mock_add_task.assert_called_once()
    assert isinstance(mock_add_task.call_args.args[0], FARequest)


@pytest.mark.parametrize(
    "request_, job",
    [(fa_request, "FAJob"), (preproc_request, "PreprocJob")],
    ids=["federated_analytics", "preprocessing"],
)
def test_node_task_manager_runs_the_job_and_replies(
    mocker, task_queue, node_env, request_, job
):
    """Tests `task_manager` runs the request's job and sends its reply"""
    task_queue.get.side_effect = [request_, SystemExit]
    job_instance = mocker.patch(f"fedbiomed.node.node.{job}").return_value

    with pytest.raises(SystemExit):
        node_env.node.task_manager()

    job_instance.run.assert_called_once()
    node_env.grpc_send.assert_called_once()


@pytest.fixture
def diagnostics_env(tmp_path, node_db_path):
    """A node configuration over a real certificate registry.

    Nothing is patched here: the diagnostics open the certificate database
    themselves, and a mocked manager hides both how they open it and what the
    rules of a real registry are.
    """
    own = tmp_path / "own"
    own.mkdir()
    key_file, pem_file = CertificateManager.generate_self_signed_ssl_certificate(
        certificate_folder=str(own),
        certificate_name="node",
        component_id="test-id",
        purpose=CERT_PURPOSE_CLIENT,
    )

    config = NodeConfig(str(tmp_path))
    cfg = configparser.ConfigParser()
    cfg["default"] = {
        "id": "test-id",
        "name": "test-name",
        "db": node_db_path,
    }
    cfg["researcher"] = {"ip": "researcher.example.org", "port": "5151"}
    cfg["authentication"] = {"mutual_authentication": "True"}
    cfg["certificate"] = {"private_key": key_file, "public_key": pem_file}
    config._cfg = cfg

    def register(certificate, component_id, hand_written=False):
        """Register a certificate, or write one `register` would refuse.

        `hand_written` reaches past the rules, for the states the diagnostics
        exist to report: a registry can only hold them because it predates the
        rules or was edited by hand.
        """
        db_path = config.getpath("default", "db")
        # Opened first in both cases: it creates the table
        manager = CertificateManager(
            db_path=db_path, component_type=config.COMPONENT_TYPE
        )
        if hand_written:
            with get_database(db_path).transaction() as session:
                session.merge(
                    CertificateEntry(component_id=component_id, certificate=certificate)
                )
        else:
            manager.register(
                certificate=certificate, component_id=component_id, upsert=True
            )

    return SimpleNamespace(
        config=config,
        register=register,
        tmp_path=tmp_path,
        certificate_path=pem_file,
        key_path=key_file,
        researcher_certificate=_researcher_certificate(
            tmp_path, "researcher.example.org"
        ),
    )


def _severities(diagnostics):
    return [diagnostic.severity for diagnostic in diagnostics]


def test_diagnostics_are_silent_on_a_node_ready_to_connect(diagnostics_env):
    """One researcher certificate naming the host it is dialled at is the good case."""
    diagnostics_env.register(diagnostics_env.researcher_certificate, "researcher-id")

    assert certificate_diagnostics(diagnostics_env.config) == []


def test_diagnostics_report_no_certificate_to_pin(diagnostics_env):
    """Mutual authentication with an empty registry stops the node."""
    diagnostics = certificate_diagnostics(diagnostics_env.config)

    assert _severities(diagnostics) == [DiagnosticSeverity.PROBLEM]
    assert "no researcher certificate is registered" in diagnostics[0].message


def test_diagnostics_ignore_an_empty_registry_without_mutual_authentication(
    diagnostics_env,
):
    """The node pins nothing, so an empty registry is what it is meant to be."""
    diagnostics_env.config._cfg["authentication"]["mutual_authentication"] = "False"

    assert certificate_diagnostics(diagnostics_env.config) == []


def test_diagnostics_report_an_ambiguous_registry(diagnostics_env):
    """A node pins the single registered certificate, so several is unresolvable."""
    diagnostics_env.register(diagnostics_env.researcher_certificate, "researcher-id")
    diagnostics_env.register(
        _researcher_certificate(diagnostics_env.tmp_path, "other.example.org"),
        "other-researcher",
        hand_written=True,
    )

    diagnostics = certificate_diagnostics(diagnostics_env.config)

    assert DiagnosticSeverity.PROBLEM in _severities(diagnostics)
    assert "2 certificates are registered" in diagnostics[0].message


def test_diagnostics_only_warn_about_the_registry_without_mutual_authentication(
    diagnostics_env,
):
    """Nothing is pinned, so the same registry is worth fixing but stops nothing."""
    diagnostics_env.register(diagnostics_env.researcher_certificate, "researcher-id")
    diagnostics_env.register(
        _researcher_certificate(diagnostics_env.tmp_path, "other.example.org"),
        "other-researcher",
        hand_written=True,
    )
    diagnostics_env.config._cfg["authentication"]["mutual_authentication"] = "False"

    assert DiagnosticSeverity.PROBLEM not in _severities(
        certificate_diagnostics(diagnostics_env.config)
    )


def test_diagnostics_report_a_registered_certificate_naming_no_host(diagnostics_env):
    """The node verifies the researcher under a name the certificate has to carry."""
    folder = diagnostics_env.tmp_path / "no-san"
    folder.mkdir()
    _, pem_file = CertificateManager.generate_self_signed_ssl_certificate(
        certificate_folder=str(folder),
        certificate_name="researcher",
        component_id="researcher-id",
        purpose=CERT_PURPOSE_SERVER,
    )
    with open(pem_file) as file:
        diagnostics_env.register(file.read(), "researcher-id", hand_written=True)

    diagnostics = certificate_diagnostics(diagnostics_env.config)

    assert DiagnosticSeverity.PROBLEM in _severities(diagnostics)
    assert any("states no host" in d.message for d in diagnostics)


def test_diagnostics_warn_when_the_certificate_names_another_host(diagnostics_env):
    """The channel still connects, verified under the first name it carries."""
    diagnostics_env.register(
        _researcher_certificate(diagnostics_env.tmp_path, "elsewhere.example.org"),
        "researcher-id",
    )

    diagnostics = certificate_diagnostics(diagnostics_env.config)

    assert _severities(diagnostics) == [DiagnosticSeverity.WARNING]
    assert "does not include the configured researcher host" in diagnostics[0].message


def test_diagnostics_accept_two_loopback_forms_as_the_same_machine(diagnostics_env):
    """A node on the researcher's own machine dials whichever form it configured."""
    diagnostics_env.config._cfg["researcher"]["ip"] = "127.0.0.1"
    diagnostics_env.register(
        _researcher_certificate(diagnostics_env.tmp_path, "localhost"),
        "researcher-id",
    )

    assert certificate_diagnostics(diagnostics_env.config) == []


@pytest.mark.parametrize("missing", ["private_key", "public_key"])
def test_diagnostics_report_the_node_identity_it_cannot_read(diagnostics_env, missing):
    """The node reads both to present its identity, so either one missing stops it."""
    diagnostics_env.register(diagnostics_env.researcher_certificate, "researcher-id")
    os.remove(diagnostics_env.config.getpath("certificate", missing))

    diagnostics = certificate_diagnostics(diagnostics_env.config)

    assert DiagnosticSeverity.PROBLEM in _severities(diagnostics)
    assert any("is missing from" in d.message for d in diagnostics)


def test_diagnostics_report_an_unreadable_node_certificate(diagnostics_env):
    """A file that is not PEM cannot be presented, whatever else is in order."""
    diagnostics_env.register(diagnostics_env.researcher_certificate, "researcher-id")
    with open(diagnostics_env.certificate_path, "w") as file:
        file.write("not a certificate")

    diagnostics = certificate_diagnostics(diagnostics_env.config)

    assert DiagnosticSeverity.PROBLEM in _severities(diagnostics)
    assert any("not readable PEM" in d.message for d in diagnostics)


def test_diagnostics_leave_the_node_certificate_alone_without_mutual_authentication(
    diagnostics_env,
):
    """The node presents no identity, so its own pair is not read at all."""
    diagnostics_env.register(diagnostics_env.researcher_certificate, "researcher-id")
    os.remove(diagnostics_env.config.getpath("certificate", "private_key"))
    diagnostics_env.config._cfg["authentication"]["mutual_authentication"] = "False"

    assert certificate_diagnostics(diagnostics_env.config) == []


@pytest.mark.parametrize(
    "days, severity, wording",
    [
        (-1, DiagnosticSeverity.PROBLEM, "expired on"),
        (10, DiagnosticSeverity.WARNING, "expires on"),
    ],
)
def test_diagnostics_report_a_registered_certificate_by_its_expiry(
    mocker, diagnostics_env, days, severity, wording
):
    """An expired certificate is refused at the handshake; a near one is a warning.

    Certificates are issued with a fixed multi-year validity, so the expiry the
    registry reports is scripted rather than generated.
    """
    diagnostics_env.register(diagnostics_env.researcher_certificate, "researcher-id")
    expiry = datetime.now(timezone.utc) + timedelta(days=days)

    mocker.patch(
        "fedbiomed.node.node.expiring_certificates",
        return_value=[("researcher-id", expiry)],
    )

    diagnostics = certificate_diagnostics(diagnostics_env.config)

    assert severity in _severities(diagnostics)
    assert any(wording in d.message for d in diagnostics)


@pytest.mark.parametrize(
    "days, severity, wording",
    [
        (-1, DiagnosticSeverity.PROBLEM, "expired on"),
        (10, DiagnosticSeverity.WARNING, "expires on"),
    ],
)
def test_diagnostics_report_the_node_certificate_by_its_expiry(
    mocker, diagnostics_env, days, severity, wording
):
    """The researcher refuses an expired node, so the node's own expiry stops it too.

    Certificates are issued with a fixed multi-year validity, so the expiry read
    back is scripted rather than generated.
    """
    diagnostics_env.register(diagnostics_env.researcher_certificate, "researcher-id")
    expiry = datetime.now(timezone.utc) + timedelta(days=days)

    mocker.patch("fedbiomed.node.node.certificate_expiry", return_value=expiry)

    diagnostics = certificate_diagnostics(diagnostics_env.config)

    assert severity in _severities(diagnostics)
    assert any(wording in d.message for d in diagnostics)


def test_certificate_diagnostic_serializes_for_the_surfaces_that_send_it():
    """The GUI sends findings as plain values; the severity travels as its name."""
    diagnostic = CertificateDiagnostic(DiagnosticSeverity.WARNING, "something to fix")

    assert diagnostic.to_dict() == {
        "severity": "warning",
        "message": "something to fix",
    }


def test_node_context_builds_its_managers_from_the_config(mocker):
    datasets = mocker.patch("fedbiomed.node.node.DatasetManager")
    plans = mocker.patch("fedbiomed.node.node.TrainingPlanSecurityManager")
    config = MagicMock()

    context = NodeContext(config)

    assert context.config is config
    datasets.assert_called_once_with(
        config.getpath.return_value, min_samples=config.getint.return_value
    )
    config.getint.assert_called_once_with("security", "minimum_samples")
    assert context.dataset_manager is datasets.return_value
    plans.assert_called_once()
    assert context.tp_security_manager is plans.return_value
