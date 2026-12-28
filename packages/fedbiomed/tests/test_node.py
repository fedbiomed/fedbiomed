import configparser
import os
import threading
import time
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from fedbiomed.common.certificate_manager import (
    CERT_PURPOSE_CLIENT,
    CERT_PURPOSE_SERVER,
    CertificateManager,
)
from fedbiomed.common.constants import JOBS_FOLDER_NAME, ErrorNumbers, Stats
from fedbiomed.common.db import get_database
from fedbiomed.common.db_entries import CertificateEntry
from fedbiomed.common.exceptions import (
    FedbiomedCertificateError,
    FedbiomedError,
    FedbiomedTaskQueueError,
)
from fedbiomed.common.jobs import JobOutcome, JobStatus, JobStore, JobTopic
from fedbiomed.common.message import (
    ErrorMessage,
    FARequest,
    FeedbackMessage,
    ListRequest,
    OverlayMessage,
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
    """Node instance with transport and manager dependencies patched.

    Its job engine is real, on the test database; its workers run only when a test
    calls `job_manager.serve`.
    """
    mocker.patch(
        "fedbiomed.transport.controller.GrpcController.__init__",
        autospec=True,
        return_value=None,
    )
    grpc_send = mocker.patch(
        "fedbiomed.transport.controller.GrpcController.send", autospec=True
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

    node = Node(node_config)
    yield SimpleNamespace(
        node=node,
        node_config=node_config,
        grpc_send=grpc_send,
        model_manager=model_manager,
    )
    node.stop_jobs("test teardown")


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


def _wait_for(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("condition not met in time")


def _sent(grpc_send):
    """Messages the node sent, in order."""
    return [call.args[1] for call in grpc_send.call_args_list]


def _job(kind="PingRequest", **fields):
    """Row of a job, as the job engine hands it to the node."""
    return {
        "job_id": "job_1",
        "kind": kind,
        "owner_id": "researcher-id",
        "request_id": "request-1",
        "experiment_id": "experiment-1",
        **fields,
    }


@pytest.fixture
def submit(mocker, node_env):
    return mocker.patch.object(
        node_env.node._job_manager, "submit", return_value="job_1"
    )


def test_node_on_message_submits_the_request_and_logs_it(mocker, submit, node_env):
    """A request is stored as a job of its kind, with its ids"""
    security_event = mocker.patch("fedbiomed.node.node.logger.security_event")
    request = replace(train_request, request_id="request-1")

    node_env.node.on_message(request.to_dict())

    submit.assert_called_once_with(
        "TrainRequest",
        request.to_dict(),
        request_id="request-1",
        owner_id=request.researcher_id,
        experiment_id=request.experiment_id,
    )
    queued = security_event.call_args.kwargs
    assert queued["operation"] == "task_queued"
    assert queued["message_type"] == "TrainRequest"
    assert (queued["request_id"], queued["researcher_id"], queued["experiment_id"]) == (
        "request-1",
        request.researcher_id,
        request.experiment_id,
    )


@pytest.mark.parametrize(
    "request_",
    [
        train_request,
        secagg_request,
        fa_request,
        preproc_request,
        ping_request,
        list_request,
        search_request,
        tp_status_request,
        secagg_delete_request,
    ],
    ids=lambda r: type(r).__name__,
)
def test_node_on_message_submits_requests_as_jobs(submit, node_env, request_):
    """Every request kind is a job; none is answered on the transport thread"""
    node_env.node.on_message(request_.to_dict())

    submit.assert_called_once()
    assert submit.call_args.args == (type(request_).__name__, request_.to_dict())
    node_env.grpc_send.assert_not_called()


def test_node_on_message_train_logs_request_lifecycle(mocker, submit, node_env):
    """Tests that train requests emit the new structured debug logs."""
    # Own id: expecting it via the same getattr would compare None to None.
    request = replace(train_request, request_id="request-1")
    logger_debug = mocker.patch("fedbiomed.node.node.logger.debug")

    node_env.node.on_message(request.to_dict())

    submit.assert_called_once()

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


def test_node_on_message_request_that_cannot_be_queued_is_an_error(
    mocker, submit, node_env
):
    """The researcher gets an error, without the internal cause"""
    security_event = mocker.patch("fedbiomed.node.node.logger.security_event")
    submit.side_effect = FedbiomedTaskQueueError("disk full at /secret/path")

    node_env.node.on_message(replace(ping_request, request_id="request-1").to_dict())

    error = node_env.grpc_send.call_args.args[1]
    assert isinstance(error, ErrorMessage)
    assert error.errnum == ErrorNumbers.FB300.name
    assert error.request_id == "request-1"
    assert "/secret/path" not in error.extra_msg
    operations = [c.kwargs["operation"] for c in security_event.call_args_list]
    assert "task_queued" not in operations


def test_node_on_message_overlay_goes_to_the_n2n_router(submit, node_env):
    """Overlay messages stay control messages, not jobs"""
    overlay = OverlayMessage(
        researcher_id="researcher-id",
        node_id="other-node",
        dest_node_id="test-id",
        overlay=b"payload",
        setup=True,
        salt=b"",
        nonce=b"",
    )

    node_env.node.on_message(overlay.to_dict())

    node_env.node._n2n_router.submit.assert_called_once_with(overlay)
    submit.assert_not_called()


def test_node_on_message_unknown_command(node_env):
    """Tests Exception is handled if command is not a known command
    (in `on_message` method)"""
    ping_reply = PingReply(researcher_id="r1", node_id="n1", node_name="n1_name")

    # action
    node_env.node.on_message(ping_reply.to_dict())
    error = node_env.grpc_send.call_args.args[1]
    assert isinstance(error, ErrorMessage)
    assert error.errnum == ErrorNumbers.FB301.name


def test_node_on_message_fail_msg_not_deserializable(node_env):
    """Tests case where a error raised (because unable to deserialize message)"""
    # Not desearializable
    ping_msg = {"researcher_id": "re1", "request_id": "1234"}

    node_env.node.on_message(ping_msg)

    error = node_env.grpc_send.call_args.args[1]
    assert isinstance(error, ErrorMessage)
    assert error.errnum == ErrorNumbers.FB301.name


@pytest.mark.parametrize(
    "status", [JobStatus.SUCCEEDED, JobStatus.FAILED], ids=["succeeded", "failed"]
)
def test_node_on_job_done_sends_the_reply(mocker, node_env, status):
    """A reply the job returned is sent as is, failed or not"""
    security_event = mocker.patch("fedbiomed.node.node.logger.security_event")
    reply = SecaggDeleteReply(
        researcher_id="researcher-id",
        node_id="test-id",
        node_name="test-name",
        secagg_id="s",
        success=status == JobStatus.SUCCEEDED,
        request_id="request-1",
    )

    node_env.node._on_job_done(_job(), JobOutcome("job_1", status, reply))

    assert _sent(node_env.grpc_send) == [reply]
    assert security_event.call_args.kwargs["operation"] == "SecaggDeleteReply_sent"


@pytest.mark.parametrize(
    "errnum, sent_errnum",
    [("FB313", "FB313"), ("not-a-code", "FB300"), (None, "FB300")],
    ids=["known", "unknown", "none"],
)
def test_node_on_job_done_sends_an_error_reply(node_env, errnum, sent_errnum):
    """An error reply keeps its error number, or falls back to FB300"""
    error = ErrorMessage(
        researcher_id="researcher-id",
        node_id="test-id",
        node_name="test-name",
        extra_msg="no data",
        errnum=errnum,
        request_id="request-1",
    )

    node_env.node._on_job_done(
        _job(), JobOutcome("job_1", JobStatus.FAILED, error, "no data")
    )

    (sent,) = _sent(node_env.grpc_send)
    assert isinstance(sent, ErrorMessage)
    assert (sent.errnum, sent.extra_msg) == (sent_errnum, "no data")
    assert (sent.request_id, sent.researcher_id) == ("request-1", "researcher-id")


def test_node_on_job_done_exception_is_a_round_error(node_env):
    """A job that raised is answered FB300, as the task loop did"""
    node_env.node._on_job_done(
        _job(), JobOutcome("job_1", JobStatus.FAILED, None, "boom")
    )

    (sent,) = _sent(node_env.grpc_send)
    assert isinstance(sent, ErrorMessage)
    assert (sent.errnum, sent.extra_msg) == ("FB300", "Round error: boom")
    assert sent.request_id == "request-1"


def test_node_on_job_done_cancel_is_answered_fb328(node_env):
    """A cancelled job is answered FB328, whatever it returned"""
    reply = PingReply(
        researcher_id="researcher-id", node_id="test-id", node_name="test-name"
    )
    message = "Job job_1 cancelled by node_cli: operator"

    node_env.node._on_job_done(
        _job(), JobOutcome("job_1", JobStatus.CANCELLED, reply, message)
    )

    (sent,) = _sent(node_env.grpc_send)
    assert isinstance(sent, ErrorMessage)
    assert sent.errnum == "FB328"
    assert message in sent.extra_msg
    assert sent.request_id == "request-1"


def test_node_init_ends_the_jobs_a_previous_run_left(mocker, node_env):
    """Jobs left active by a stopped node are ended when the next one starts"""
    store = JobStore(
        node_env.node_config.getpath("default", "db"),
        os.path.join(node_env.node_config.root, JOBS_FOLDER_NAME),
    )
    running = store.create("TrainRequest", status=JobStatus.RUNNING)
    queued = store.create("PingRequest", owner_id="researcher-id")
    security_event = mocker.patch("fedbiomed.node.node.logger.security_event")

    node = Node(node_env.node_config)
    node.stop_jobs("test")

    for job in (running, queued):
        assert store.get(job["job_id"])["status"] == JobStatus.INTERRUPTED.value
    interrupted = [
        c.kwargs["job_id"]
        for c in security_event.call_args_list
        if c.kwargs.get("operation") == "job_interrupted"
    ]
    assert interrupted == [running["job_id"], queued["job_id"]]


def test_node_jobs_run_until_stopped(node_env):
    """Requests are run by the workers and answered; `stop_jobs` ends the loop"""
    thread = threading.Thread(target=node_env.node.job_manager.serve, daemon=True)
    thread.start()
    request = replace(ping_request, request_id="request-1")

    node_env.node.on_message(request.to_dict())

    _wait_for(lambda: node_env.grpc_send.called)
    (reply,) = _sent(node_env.grpc_send)
    assert isinstance(reply, PingReply)
    assert (reply.request_id, reply.node_id) == ("request-1", "test-id")

    node_env.node.stop_jobs("test")
    thread.join(5)
    assert not thread.is_alive()


def test_node_forwards_job_scalars_to_the_researcher(node_env):
    """Scalars published by a job reach the researcher as feedback"""
    scalar = {
        "node_id": "test-id",
        "node_name": "test-name",
        "experiment_id": "experiment-1",
        "train": True,
        "test": False,
        "test_on_global_updates": False,
        "test_on_local_updates": False,
        "metric": {"loss": 0.5},
        "iteration": 1,
        "epoch": 1,
        "num_samples_trained": 10,
        "total_samples": 10,
        "batch_samples": 10,
        "num_batches": 1,
    }

    node_env.node._events.publish(JobTopic.LOG_SCALAR, scalar, _job("TrainRequest"))

    assert node_env.node._events.flush("job_1")
    (feedback,) = _sent(node_env.grpc_send)
    assert isinstance(feedback, FeedbackMessage)
    assert feedback.researcher_id == "researcher-id"
    assert feedback.scalar.metric == {"loss": 0.5}


def test_node_start_messaging_normal_case_scenario(mocker, node_env):
    """Tests `start_messaging` method (normal_case_scenario)"""
    msg_start = mocker.patch("fedbiomed.transport.controller.GrpcController.start")

    node_env.node.start_messaging(True)

    msg_start.assert_called_once_with(True)


def test_node_send_error_logs_debug_context(mocker, node_env):
    """Tests `send_error` emits the new debug traces before and after dispatch."""

    errnum = ErrorNumbers.FB100
    extra_msg = "this is a test_send_error"
    researcher_id = "researcher_id_1224"
    logger_debug = mocker.patch("fedbiomed.node.node.logger.debug")
    logger_error = mocker.patch("fedbiomed.node.node.logger.error")

    node_env.node.send_error(errnum, extra_msg, researcher_id)

    node_env.grpc_send.assert_called_once()
    logger_error.assert_called_once()

    debug_calls = logger_debug.call_args_list
    assert any(
        call.args[0]
        == "Preparing error reply errnum=%s req=%s researcher=%s broadcast=%s connected=%s destination=%s:%s msg_len=%d"
        and call.args[1:]
        == (
            errnum.name,
            None,
            researcher_id,
            False,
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
        == "Error reply dispatched errnum=%s req=%s researcher=%s broadcast=%s connected=%s"
        and call.args[1:] == (errnum.name, None, researcher_id, False, False)
        for call in debug_calls
    )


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
