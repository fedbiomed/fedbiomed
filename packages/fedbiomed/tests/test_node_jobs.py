import configparser
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fedbiomed.common.constants import (
    ErrorNumbers,
    Stats,
    __messaging_protocol_version__,
)
from fedbiomed.common.jobs import CancelToken, JobContext
from fedbiomed.common.message import (
    AdditiveSSSetupRequest,
    ApprovalRequest,
    ErrorMessage,
    FARequest,
    ListReply,
    ListRequest,
    PingReply,
    PingRequest,
    PreprocRequest,
    SearchReply,
    SearchRequest,
    SecaggDeleteReply,
    SecaggDeleteRequest,
    SecaggRequest,
    TrainingPlanStatusRequest,
    TrainReply,
    TrainRequest,
)
from fedbiomed.node.config import NodeConfig
from fedbiomed.node.history_monitor import HistoryMonitor
from fedbiomed.node.jobs import (
    AdditiveSSSetupJob,
    ApprovalJob,
    FAJob,
    ListJob,
    NodeJobDeps,
    PingJob,
    PreprocJob,
    SearchJob,
    SecaggDeleteJob,
    SecaggSetupJob,
    TrainingPlanStatusJob,
    TrainJob,
    build_router,
)

NODE_ID = "test-id"
NODE_NAME = "test-name"
NODE_ARGS = {"gpu": False}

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
    request_id="request-1",
)

secagg_request = SecaggRequest(
    researcher_id="r1",
    experiment_id="experiment-id",
    secagg_id="secagg-id",
    parties=["n1", "n2"],
    element=0,
    request_id="request-2",
)

additive_request = AdditiveSSSetupRequest(
    researcher_id="r1",
    experiment_id="experiment-id",
    secagg_id="secagg-id",
    parties=["n1", "n2"],
    element=1,
    request_id="request-4",
)

secagg_delete_request = SecaggDeleteRequest(
    researcher_id="researcher_id_1234",
    secagg_id="my_test_secagg_id",
    element=0,
    experiment_id="a_dummy_experiment_id",
    request_id="request-3",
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

approval_request = ApprovalRequest(
    researcher_id="r", description="d", training_plan="class TP: pass"
)

status_request = TrainingPlanStatusRequest(
    researcher_id="r", experiment_id="e", training_plan="class MM:;pass"
)

dataset_entry = {"dataset_id": "dataset_id_1234", "path": "/path/to/my/dataset"}
databases = [{"dataset_id": "1234", "path": "/path/to/my/dataset"}]


@pytest.fixture
def config(tmp_path, node_db_path):
    node_config = NodeConfig(str(tmp_path))
    cfg = configparser.ConfigParser()
    cfg["default"] = {"id": NODE_ID, "name": NODE_NAME, "db": node_db_path}
    cfg["researcher"] = {"ip": "test", "port": "5151"}
    cfg["security"] = {
        "training_plan_approval": "True",
        "allow_preproc": "True",
        "allow_federated_analytics": "True",
        "minimum_samples": "0",
        "secure_aggregation": "False",
        "force_secure_aggregation": "False",
        "secagg_insecure_validation": "True",
    }
    node_config._cfg = cfg
    return node_config


@pytest.fixture
def dataset_manager():
    manager = MagicMock()
    manager.get_dataset.return_value = dataset_entry
    manager.search_by_tags.return_value = databases
    manager.list_my_datasets.return_value = databases
    manager.obfuscate_private_information.side_effect = lambda x: x
    return manager


@pytest.fixture
def tp_security_manager():
    return MagicMock()


@pytest.fixture
def node_context(config, dataset_manager, tp_security_manager):
    return SimpleNamespace(
        config=config,
        dataset_manager=dataset_manager,
        tp_security_manager=tp_security_manager,
    )


@pytest.fixture
def deps(node_context):
    return NodeJobDeps(
        context=node_context,
        node_id=NODE_ID,
        node_name=NODE_NAME,
        node_args=NODE_ARGS,
        n2n_router=MagicMock(),
        grpc_client=MagicMock(),
        pending_requests=MagicMock(),
        controller_data=MagicMock(),
    )


@pytest.fixture
def ctx(tmp_path):
    job = {
        "job_id": "job_1",
        "owner_id": "researcher-id",
        "experiment_id": "experiment-1",
        "request_id": "request-1",
    }
    return JobContext(
        job=job,
        workspace=str(tmp_path),
        workdir=str(tmp_path),
        cancel_token=CancelToken("job_1"),
        _publish=MagicMock(),
    )


def _assert_error(reply, request, errnum):
    assert isinstance(reply, ErrorMessage), reply
    assert reply.errnum == errnum.name
    assert reply.request_id == request.request_id
    assert reply.researcher_id == request.researcher_id
    assert (reply.node_id, reply.node_name) == (NODE_ID, NODE_NAME)


# Router and base job


def test_router_registers_every_request_kind_in_its_lane(deps):
    router = build_router(deps)

    long = ("TrainRequest", "SecaggRequest", "AdditiveSSSetupRequest")
    long += ("FARequest", "PreprocRequest")
    immediate = ("PingRequest", "SearchRequest", "ListRequest", "ApprovalRequest")
    immediate += ("TrainingPlanStatusRequest", "SecaggDeleteRequest")
    for kind in long:
        assert router.get(kind).queue == "long"
    for kind in immediate:
        assert router.get(kind).queue == "immediate"
    assert not router.has("PingReply")
    assert not router.has("OverlayMessage")


def _db(deps):
    return deps.context.config.getpath("default", "db")


# What each job takes from the node's deps
_WIRING = [
    (
        train_request,
        TrainJob,
        {
            "_dataset_manager": lambda d: d.context.dataset_manager,
            "_tp_security_manager": lambda d: d.context.tp_security_manager,
            "_node_args": lambda d: d.node_args,
        },
    ),
    (
        secagg_request,
        SecaggSetupJob,
        {
            "_db": _db,
            "_n2n_router": lambda d: d.n2n_router,
            "_grpc_client": lambda d: d.grpc_client,
            "_pending_requests": lambda d: d.pending_requests,
            "_controller_data": lambda d: d.controller_data,
        },
    ),
    (additive_request, AdditiveSSSetupJob, {"_n2n_router": lambda d: d.n2n_router}),
    (fa_request, FAJob, {"_dataset_manager": lambda d: d.context.dataset_manager}),
    (
        preproc_request,
        PreprocJob,
        {"_dataset_manager": lambda d: d.context.dataset_manager},
    ),
    (PingRequest(researcher_id="r"), PingJob, {}),
    (
        SearchRequest(researcher_id="r", tags=["x"]),
        SearchJob,
        {"_dataset_manager": lambda d: d.context.dataset_manager},
    ),
    (
        ListRequest(researcher_id="r"),
        ListJob,
        {"_dataset_manager": lambda d: d.context.dataset_manager},
    ),
    (
        approval_request,
        ApprovalJob,
        {"_tp_security_manager": lambda d: d.context.tp_security_manager},
    ),
    (
        status_request,
        TrainingPlanStatusJob,
        {"_tp_security_manager": lambda d: d.context.tp_security_manager},
    ),
    (secagg_delete_request, SecaggDeleteJob, {"_db": _db}),
]


@pytest.mark.parametrize(
    "request_, job_class, wired", _WIRING, ids=[w[1].__name__ for w in _WIRING]
)
def test_router_builds_each_job_from_the_node(deps, ctx, request_, job_class, wired):
    job = build_router(deps).build(type(request_).__name__, ctx, request_)

    assert type(job) is job_class
    assert job._request is request_
    assert (job._node_id, job._node_name) == (NODE_ID, NODE_NAME)
    for attribute, expected in wired.items():
        assert getattr(job, attribute) == expected(deps), attribute


def test_decode_and_encode_round_trip():
    request = TrainJob.decode(train_request.to_dict())

    assert request == train_request
    job = PingJob(PingRequest(researcher_id="r"), NODE_ID, NODE_NAME)
    assert job.encode_result(request) == train_request.to_dict()


def test_describe_keeps_a_small_summary():
    assert TrainJob.describe(train_request) == {
        "dataset_id": "dataset_id_1234",
        "round": 1,
        "training_plan_class": "MyTrainingPlan",
    }
    assert SecaggSetupJob.describe(secagg_request) == {"secagg_id": "secagg-id"}
    assert PingJob.describe(PingRequest(researcher_id="r")) is None


def test_error_of():
    job = PingJob(PingRequest(researcher_id="r"), NODE_ID, NODE_NAME)
    error = ErrorMessage(
        researcher_id="r", node_id="n", node_name="nn", extra_msg="bad", errnum="FB300"
    )
    failed = MagicMock(success=False, msg="")
    ok = PingReply(researcher_id="r", node_id="n", node_name="nn")

    assert job.error_of(error) == "bad"
    assert job.error_of(failed) == "Request failed"
    assert job.error_of(MagicMock(success=False, msg="why")) == "why"
    assert job.error_of(ok) is None


# Training


@pytest.fixture
def round_class(mocker):
    round_class = mocker.patch("fedbiomed.node.jobs._train_job.Round", autospec=True)
    round_ = round_class.return_value
    round_.initialize_arguments.return_value = None
    round_.dataset_entry = dataset_entry
    round_.run_model_training.return_value = MagicMock(spec=TrainReply, success=True)
    return round_class


@pytest.fixture
def monitor():
    return MagicMock(spec=HistoryMonitor)


@pytest.fixture
def train_job(node_context, monitor):
    def make(request=train_request):
        return TrainJob(
            request,
            NODE_ID,
            NODE_NAME,
            node_context=node_context,
            node_args=NODE_ARGS,
            history_monitor=monitor,
        )

    return make


def test_train_runs_the_round_and_returns_its_reply(mocker, round_class, train_job):
    security_event = mocker.patch(
        "fedbiomed.node.jobs._train_job.logger.security_event"
    )

    reply = train_job().run()

    round_ = round_class.return_value
    assert reply is round_.run_model_training.return_value
    assert reply.request_id == train_request.request_id
    round_.run_model_training.assert_called_once_with(
        tp_approval=True,
        secagg_insecure_validation=True,
        secagg_active=False,
        force_secagg=False,
        secagg_arguments=None,
    )
    operations = [c.kwargs["operation"] for c in security_event.call_args_list]
    assert operations == ["training_round_start", "training_round_complete"]


def test_train_create_gives_the_round_a_monitor_of_the_job(round_class, deps, ctx):
    TrainJob.create(ctx, train_request, deps).run()

    monitor = round_class.call_args.kwargs["history_monitor"]
    assert isinstance(monitor, HistoryMonitor)
    assert monitor.experiment_id == "experiment-1"
    assert monitor.researcher_id == "researcher-id"


def test_train_without_dataset_is_an_error(round_class, dataset_manager, train_job):
    dataset_manager.get_dataset.return_value = None

    reply = train_job().run()

    _assert_error(reply, train_request, ErrorNumbers.FB313)
    assert ErrorNumbers.FB313.value in reply.extra_msg
    round_class.assert_not_called()


def test_train_initialize_arguments_failure_is_an_error(mocker, round_class, train_job):
    round_ = round_class.return_value
    round_.initialize_arguments.side_effect = Exception("init-args-boom")
    logger_debug = mocker.patch("fedbiomed.node.jobs._train_job.logger.debug")

    reply = train_job().run()

    _assert_error(reply, train_request, ErrorNumbers.FB300)
    assert "init-args-boom" not in reply.extra_msg
    assert logger_debug.called
    round_.run_model_training.assert_not_called()


def test_train_invalid_arguments_is_an_error(round_class, train_job):
    round_class.return_value.initialize_arguments.return_value = "bad epochs"

    reply = train_job().run()

    _assert_error(reply, train_request, ErrorNumbers.FB300)
    assert "bad epochs" in reply.extra_msg


def test_train_uses_the_data_loading_plan_of_the_dataset(
    round_class, dataset_manager, train_job
):
    dataset_manager.get_dataset.return_value = {**dataset_entry, "dlp_id": "dlp-1"}

    train_job().run()

    dataset_manager.get_dlp_by_id.assert_called_once_with("dlp-1")
    assert (
        round_class.call_args.kwargs["dlp_and_loading_block_metadata"]
        is dataset_manager.get_dlp_by_id.return_value
    )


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
def test_train_maps_request_to_round_arguments(
    round_class,
    train_job,
    config,
    tp_security_manager,
    monitor,
    secagg_arguments,
    round_,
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

    train_job(TrainRequest(**request_dict)).run()

    round_class.assert_called_once_with(
        root_dir=config.root,
        db=config.get("default", "db"),
        node_id=NODE_ID,
        node_name=NODE_NAME,
        training_plan=request_dict["training_plan"],
        training_plan_class=request_dict["training_plan_class"],
        model_kwargs=request_dict["model_args"],
        training_kwargs=request_dict["training_args"],
        training=True,
        dataset_entry=dataset_entry,
        params=request_dict["params"],
        experiment_id=request_dict["experiment_id"],
        researcher_id=request_dict["researcher_id"],
        history_monitor=monitor,
        aggregator_args=None,
        node_args=NODE_ARGS,
        tp_security_manager=tp_security_manager,
        random_seed=request_dict["random_seed"],
        round_number=round_,
        dlp_and_loading_block_metadata=None,
        aux_vars=request_dict["optim_aux_var"],
    )


# Secure aggregation


@pytest.fixture
def n2n():
    """Node-to-node arguments of a secagg setup job."""
    return {
        "db": "node.db",
        "n2n_router": MagicMock(),
        "grpc_client": MagicMock(),
        "pending_requests": MagicMock(),
        "controller_data": MagicMock(),
    }


@pytest.mark.parametrize(
    "job_class, request_",
    [(SecaggSetupJob, secagg_request), (AdditiveSSSetupJob, additive_request)],
    ids=["secagg", "additive"],
)
def test_secagg_setup_returns_the_reply(mocker, n2n, job_class, request_):
    secagg_setup = mocker.patch("fedbiomed.node.jobs._secagg_jobs.SecaggSetup")
    reply = secagg_setup.return_value.return_value.setup.return_value

    result = job_class(request_, NODE_ID, NODE_NAME, **n2n).run()

    assert result is reply
    assert reply.request_id == request_.request_id
    arguments = secagg_setup.call_args.kwargs
    assert arguments["secagg_id"] == "secagg-id"
    assert (arguments["node_id"], arguments["db"]) == (NODE_ID, "node.db")
    assert arguments["n2n_router"] is n2n["n2n_router"]
    assert arguments["controller_data"] is n2n["controller_data"]
    assert "request_id" not in arguments and "protocol_version" not in arguments


def test_secagg_setup_failure_is_an_error(mocker, n2n):
    secagg_setup = mocker.patch("fedbiomed.node.jobs._secagg_jobs.SecaggSetup")
    secagg_setup.return_value.return_value.setup.side_effect = Exception("no peer")

    reply = SecaggSetupJob(secagg_request, NODE_ID, NODE_NAME, **n2n).run()

    _assert_error(reply, secagg_request, ErrorNumbers.FB318)
    assert reply.extra_msg == "no peer"


def test_secagg_delete_removes_the_context(mocker):
    manager = mocker.patch("fedbiomed.node.jobs._secagg_jobs.SecaggManager")
    manager.return_value.return_value.remove.return_value = True

    reply = SecaggDeleteJob(secagg_delete_request, NODE_ID, NODE_NAME, "node.db").run()

    assert isinstance(reply, SecaggDeleteReply)
    assert reply.success
    assert (reply.secagg_id, reply.request_id) == ("my_test_secagg_id", "request-3")
    manager.assert_called_once_with(db="node.db", element=0)
    manager.return_value.return_value.remove.assert_called_once_with(
        secagg_id="my_test_secagg_id", experiment_id="a_dummy_experiment_id"
    )


def test_secagg_delete_of_a_missing_context_is_an_error(node_db_path):
    # No context in the real database
    job = SecaggDeleteJob(secagg_delete_request, NODE_ID, NODE_NAME, node_db_path)

    reply = job.run()

    _assert_error(reply, secagg_delete_request, ErrorNumbers.FB321)
    assert "my_test_secagg_id" in reply.extra_msg


# Immediate jobs


def test_ping_replies_with_the_node_identity():
    request = PingRequest(researcher_id="researcher-id", request_id="request-1")

    reply = PingJob(request, NODE_ID, NODE_NAME).run()

    assert isinstance(reply, PingReply)
    assert (reply.request_id, reply.researcher_id) == ("request-1", "researcher-id")
    assert (reply.node_id, reply.node_name) == (NODE_ID, NODE_NAME)


def test_search_replies_with_obfuscated_datasets(dataset_manager):
    request = SearchRequest(researcher_id="researcher-id", tags=["data"])

    reply = SearchJob(request, NODE_ID, NODE_NAME, dataset_manager).run()

    assert isinstance(reply, SearchReply)
    assert (reply.databases, reply.count) == (databases, 1)
    dataset_manager.search_by_tags.assert_called_once_with(["data"])
    dataset_manager.obfuscate_private_information.assert_called_once_with(databases)


def test_search_without_match_replies_nothing(dataset_manager):
    dataset_manager.search_by_tags.return_value = []
    request = SearchRequest(researcher_id="r", tags=["x"])

    reply = SearchJob(request, NODE_ID, NODE_NAME, dataset_manager).run()

    assert (reply.databases, reply.count) == ([], 0)
    dataset_manager.obfuscate_private_information.assert_not_called()


def test_list_replies_with_obfuscated_datasets(dataset_manager):
    request = ListRequest(researcher_id="researcher-id")

    reply = ListJob(request, NODE_ID, NODE_NAME, dataset_manager).run()

    assert isinstance(reply, ListReply)
    assert reply.success
    assert (reply.databases, reply.count) == (databases, 1)
    dataset_manager.obfuscate_private_information.assert_called_once()


def test_approval_replies_through_the_training_plan_manager(tp_security_manager):
    job = ApprovalJob(approval_request, NODE_ID, NODE_NAME, tp_security_manager)

    reply = job.run()

    reply_approval = tp_security_manager.reply_training_plan_approval_request
    assert reply is reply_approval.return_value
    reply_approval.assert_called_once_with(approval_request)


def test_training_plan_status_replies_through_the_training_plan_manager(
    tp_security_manager,
):
    job = TrainingPlanStatusJob(status_request, NODE_ID, NODE_NAME, tp_security_manager)

    reply = job.run()

    reply_status = tp_security_manager.reply_training_plan_status_request
    assert reply is reply_status.return_value
    reply_status.assert_called_once_with(status_request)
