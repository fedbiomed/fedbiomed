import os
from unittest.mock import MagicMock, create_autospec

import numpy as np
import pytest
import torch
from fedbiomed.common.constants import (
    DatasetTypes,
    SecureAggregationSchemes,
    TrainingPlanApprovalStatus,
    TrainingPlans,
)
from fedbiomed.common.dataloadingplan import DataLoadingPlan, DataLoadingPlanMixin
from fedbiomed.common.datamanager import DataManager
from fedbiomed.common.exceptions import (
    FedbiomedError,
    FedbiomedOptimizerError,
    FedbiomedRoundError,
)
from fedbiomed.common.models import TorchModel
from fedbiomed.common.optimizers import BaseOptimizer, EncryptedAuxVar, Optimizer
from fedbiomed.common.optimizers.declearn import ScaffoldAuxVar, ScaffoldClientModule
from fedbiomed.common.optimizers.generic_optimizers import DeclearnOptimizer
from fedbiomed.common.secagg_manager import SecaggDhManager, SecaggServkeyManager
from fedbiomed.common.serializer import Serializer
from fedbiomed.common.training_plans import BaseTrainingPlan
from fedbiomed.common.utils import (
    derive_seed,
    get_random_state,
    seed_all,
    set_random_state,
)
from fedbiomed.node.history_monitor import HistoryMonitor
from fedbiomed.node.node_state_manager import NodeStateManager
from fedbiomed.node.round import Round
from fedbiomed.node.secagg import SecaggRound
from fedbiomed.node.training_plan_security_manager import TrainingPlanSecurityManager
from testsupport import fake_training_plan
from testsupport.fake_training_plan import FakeDataPlan, FakeModel, FakeSamples
from testsupport.testing_data_loading_block import (
    LoadingBlockTypesForTesting,
    ModifyGetItemDP,
)

_ROUND = "fedbiomed.node.round"


class _FlatPlan(FakeDataPlan):
    """`FakeDataPlan` replying flat parameters, as secure aggregation needs."""

    def after_training_params(self, flatten=False):
        return [0.1, 0.2, 0.3, 0.4, 0.5]


class _ScaffoldPlan(_FlatPlan):
    """`_FlatPlan` training one step with Scaffold, which has auxiliary variables."""

    def __init__(self):
        super().__init__()
        self._network = torch.nn.Linear(3, 1)
        optimizer = Optimizer(lr=0.1, modules=[ScaffoldClientModule()])
        self._optimizer = DeclearnOptimizer(TorchModel(self._network), optimizer)

    def training_routine(self, **kwargs):
        self._optimizer.init_training()
        self._network(torch.ones(1, 3)).sum().backward()
        self._optimizer.step()


@pytest.fixture
def node_round(tmp_path, node_db_path, monkeypatch):
    """Training round of a node, its state stored in the node's database."""
    monkeypatch.setattr(FakeModel, "SLEEPING_TIME", 0)
    return Round(
        root_dir=str(tmp_path),
        db=node_db_path,
        node_id="test-id",
        node_name="test-node",
        tp_security_manager=MagicMock(spec=TrainingPlanSecurityManager),
        training_plan="TP",
        training_plan_class="MyTrainingPlan",
        params={},
        training_kwargs={},
        model_kwargs={},
        researcher_id="researcher-id",
        history_monitor=MagicMock(spec=HistoryMonitor),
        dataset_entry={"path": str(tmp_path), "dataset_id": "id_1234"},
        experiment_id="1234",
        training=True,
        node_args={},
        aggregator_args={},
        random_seed=42,
    )


@pytest.fixture
def load_plan(mocker):
    """Makes the round load the plan given, a `FakeDataPlan` by default."""
    mocker.patch(
        f"{_ROUND}.utils.import_class_from_spec",
        return_value=(fake_training_plan, FakeModel),
    )
    from_file = mocker.patch(f"{_ROUND}.utils.import_class_object_from_file")

    def load(plan):
        from_file.return_value = (fake_training_plan, plan)
        return plan

    load(FakeDataPlan())
    return load


def _run(node_round, previous_state_id=None, **options):
    """Runs the round, by default without approval or secure aggregation."""
    node_round.initialize_arguments(previous_state_id=previous_state_id)
    return node_round.run_model_training(
        **{
            "tp_approval": False,
            "secagg_active": False,
            "force_secagg": False,
            "secagg_insecure_validation": True,
            **options,
        }
    )


@pytest.mark.parametrize(
    "model_arguments",
    [{}, {"param1": 1234, "param2": [1, 2, 3, 4], "param3": None}],
    ids=["no model arguments", "model arguments"],
)
def test_round_trains_the_plan_and_replies_its_parameters(
    node_round, load_plan, mocker, model_arguments
):
    plan = load_plan(FakeDataPlan())
    post_init = mocker.spy(plan, "post_init")
    set_round = mocker.spy(plan, "_set_round")
    training = mocker.spy(plan, "training_routine")
    node_round.model_arguments = model_arguments

    reply = _run(node_round)

    assert reply.success
    assert reply.params == {"coefs": [1, 2, 3, 4]}
    assert reply.sample_size == len(FakeSamples())
    assert reply.dataset_id == "id_1234"
    assert post_init.call_args.kwargs["model_args"] == model_arguments
    set_round.assert_called_once_with(node_round._round)
    training.assert_called_once_with(
        history_monitor=node_round.history_monitor, node_args={}
    )


def test_round_from_training_plan_source(node_round):
    """The plan is imported from its source, saved to a file and loaded back."""
    node_round.training_plan_source = (
        "from testsupport.fake_training_plan import FakeDataPlan\n"
        "class MyTrainingPlan(FakeDataPlan):\n"
        "    pass\n"
    )

    assert _run(node_round).success


def test_invalid_training_arguments_replied(node_round):
    node_round.training_kwargs = {"test_ratio": 2}

    reply = node_round.initialize_arguments()

    assert not reply.success
    assert "FedbiomedUserInputError" in reply.msg


def test_unexpected_training_arguments_error_replied(node_round, mocker):
    """Details stay on the node."""
    mocker.patch(f"{_ROUND}.TrainingArgs", side_effect=Exception("boom"))

    reply = node_round.initialize_arguments()

    assert (reply.success, reply.msg) == (
        False,
        "Unexpected error while validating training argument. "
        "Please contact system provider",
    )


@pytest.mark.parametrize(
    "status, refusal",
    [((False, None), "not registered"), ((False, {"name": "plan"}), "not approved")],
    ids=["unknown", "not approved"],
)
def test_unapproved_training_plan_refused(node_round, status, refusal):
    node_round.tp_security_manager.check_training_plan_status.return_value = status

    reply = _run(node_round, tp_approval=True)

    assert not reply.success
    assert f"Training plan is {refusal}" in reply.msg


def test_approved_training_plan_trained(node_round, load_plan):
    status = node_round.tp_security_manager.check_training_plan_status
    status.return_value = (True, {"name": "plan"})

    assert _run(node_round, tp_approval=True).success
    status.assert_called_once_with(
        node_round.training_plan_source, TrainingPlanApprovalStatus.APPROVED
    )


@pytest.mark.parametrize(
    "step, error",
    [
        (
            f"{_ROUND}.utils.import_class_from_spec",
            "Cannot instantiate training plan object.",
        ),
        (
            "testsupport.fake_training_plan.FakeModel.save_code",
            "Cannot save the training plan to a local tmp dir",
        ),
        (
            f"{_ROUND}.utils.import_class_object_from_file",
            "Cannot load training plan object from file.",
        ),
    ],
    ids=["instantiate", "save", "load back"],
)
def test_training_plan_loading_failure_replied(
    node_round, load_plan, mocker, step, error
):
    """The plan is instantiated from its source, saved to a file and loaded back."""
    mocker.patch(step, side_effect=Exception("boom"))

    reply = _run(node_round)

    assert (reply.success, reply.msg) == (False, error)


@pytest.mark.parametrize(
    "method, error, detailed",
    [
        ("post_init", "Can't initialize training plan with the arguments.", False),
        ("set_model_params", "Cannot initialize model parameters.", False),
        ("training_routine", "Cannot train model in round:", True),
        ("training_data", "Can not create validation/train data", True),
        ("set_data_loaders", "Undetermined error while creating data", True),
    ],
    ids=[
        "initialization",
        "model parameters",
        "training",
        "training data",
        "data loaders",
    ],
)
def test_training_plan_failure_replied(
    node_round, load_plan, mocker, method, error, detailed
):
    """Training and data errors are replied with their details."""
    plan = load_plan(FakeDataPlan())
    mocker.patch.object(plan, method, side_effect=Exception("boom"))

    reply = _run(node_round)

    assert not reply.success
    assert reply.msg.startswith(error)
    assert ("boom" in reply.msg) is detailed


def test_state_saving_failure_replied(node_round, load_plan, mocker):
    """Details stay on the node."""
    mocker.patch.object(NodeStateManager, "add", side_effect=Exception("boom"))

    reply = _run(node_round)

    assert (reply.success, reply.msg) == (False, "Can't save new node state.")


def test_unknown_previous_state_replied_as_random_state_failure(node_round, load_plan):
    """The random state is restored from the previous state, which is missing."""
    reply = _run(node_round, previous_state_id="missing-state")

    assert (reply.success, reply.msg) == (False, "Can't set random state.")


def test_optimizer_refusing_auxiliary_variables_replied(node_round, load_plan):
    load_plan(_ScaffoldPlan())
    node_round.aux_vars = {"scaffold": "some-incorrect-data"}

    reply = _run(node_round)

    assert not reply.success
    assert reply.msg.startswith(
        "Cannot process Optimizer auxiliary variables: FedbiomedOptimizerError"
    )


def test_plan_failing_on_auxiliary_variables_replied(node_round, load_plan, mocker):
    plan = load_plan(_ScaffoldPlan())
    mocker.patch.object(
        plan, "filter_model_params_by_tags", side_effect=Exception("boom")
    )
    node_round.aux_vars = {"scaffold": "aux-var"}

    reply = _run(node_round)

    assert (reply.success, reply.msg) == (
        False,
        "Cannot process Optimizer auxiliary variables: Exception('boom')",
    )


def test_plan_without_optimizer_replied(node_round, load_plan, mocker):
    """Its auxiliary variables cannot be collected after training."""
    mocker.patch.object(load_plan(FakeDataPlan()), "optimizer", return_value=None)

    reply = _run(node_round)

    assert not reply.success
    assert reply.msg.startswith("Cannot collect Optimizer auxiliary variables")


@pytest.mark.parametrize(
    "error",
    [None, FedbiomedError("boom"), Exception("boom")],
    ids=["validated", "validation error", "unexpected error"],
)
def test_round_validates_before_and_after_training(
    node_round, load_plan, mocker, error
):
    """A validation failure does not stop the round."""
    plan = load_plan(FakeDataPlan())
    testing = mocker.patch.object(plan, "testing_routine", side_effect=error)
    node_round.training_kwargs = {
        "test_ratio": 0.4,
        "test_on_global_updates": True,
        "test_on_local_updates": True,
    }

    assert _run(node_round).success
    before_train = [call.kwargs["before_train"] for call in testing.call_args_list]
    assert before_train == [True, False]


def test_validation_without_testing_samples_skipped(node_round, load_plan, mocker):
    testing = mocker.spy(load_plan(FakeDataPlan()), "testing_routine")
    node_round.training_kwargs = {
        "test_ratio": 0.0,
        "test_on_global_updates": True,
        "test_on_local_updates": True,
    }

    assert _run(node_round).success
    testing.assert_not_called()


def test_testing_round_does_not_train(node_round, load_plan, mocker):
    training = mocker.spy(load_plan(FakeDataPlan()), "training_routine")
    node_round.training = False

    assert _run(node_round).success
    training.assert_not_called()


def _secagg_options(node_db_path, scheme):
    """Secure aggregation options of a round, its context stored for the node.

    Joye-Libert parties start with the researcher; LOM parties are nodes only.
    """
    if scheme is SecureAggregationSchemes.JOYE_LIBERT:
        parties = ["r-1", "test-id", "n-2"]
        context = {"server_key": 123445, "biprime": 123445}
        SecaggServkeyManager(node_db_path).add("servkey", parties, context, "1234")
    else:
        parties = ["test-id", "n-2"]
        context = {"n-2": b"k" * 32}
        SecaggDhManager(node_db_path).add("dh", parties, context, "1234")
    return {
        "secagg_active": True,
        "force_secagg": True,
        "secagg_arguments": {
            "secagg_scheme": scheme.value,
            "parties": parties,
            "secagg_random": 1.12,
            "secagg_servkey_id": "servkey",
            "secagg_dh_id": "dh",
        },
    }


@pytest.mark.parametrize(
    "scheme",
    [SecureAggregationSchemes.JOYE_LIBERT, SecureAggregationSchemes.LOM],
    ids=["joye-libert", "lom"],
)
def test_secagg_round_replies_encrypted_parameters(
    node_round, node_db_path, load_plan, scheme
):
    load_plan(_FlatPlan())

    reply = _run(node_round, **_secagg_options(node_db_path, scheme))

    assert reply.success, reply.msg
    assert reply.encrypted
    assert all(isinstance(x, int) for x in reply.params)
    assert all(isinstance(x, int) for x in reply.encryption_factor)


def test_secagg_round_encrypts_optimizer_auxiliary_variables(
    node_round, node_db_path, load_plan
):
    """Cryptable auxiliary variables are encrypted, the others sent in clear."""
    load_plan(_ScaffoldPlan())
    options = _secagg_options(node_db_path, SecureAggregationSchemes.JOYE_LIBERT)

    reply = _run(node_round, **options)

    assert reply.success, reply.msg
    aux_var = EncryptedAuxVar.from_dict(reply.optim_aux_var)
    assert len(aux_var.encrypted) == 1
    assert all(isinstance(x, int) for x in aux_var.encrypted[0])
    assert aux_var.clear_cls == [("scaffold", ScaffoldAuxVar)]
    assert len(aux_var.cleartext) == 1


def test_secagg_context_missing_replied(node_round, node_db_path, load_plan):
    """The researcher requests a context the node has not set up."""
    options = _secagg_options(node_db_path, SecureAggregationSchemes.JOYE_LIBERT)
    options["secagg_arguments"]["secagg_servkey_id"] = "unknown"

    reply = _run(node_round, **options)

    assert (reply.success, reply.msg) == (
        False,
        "Could not configure secure aggregation on node",
    )


@pytest.fixture
def plan_with_optimizer(node_round):
    """Training plan of the round, with a local weight and a declearn optimizer."""
    plan = create_autospec(BaseTrainingPlan, instance=True)
    base_optimizer = create_autospec(BaseOptimizer, instance=True)
    base_optimizer.optimizer = create_autospec(Optimizer, instance=True)
    base_optimizer.count_nb_auxvar.return_value = 0
    plan.optimizer.return_value = base_optimizer
    plan.get_model_params.return_value = {"w": 1, "w_local": 2}
    plan.filter_model_params_by_tags.return_value = {"w_local": 2}
    node_round.training_plan = plan
    return plan


def test_received_aux_vars_restored_except_for_local_weights(
    node_round, plan_with_optimizer
):
    optimizer = plan_with_optimizer.optimizer().optimizer
    node_round.aux_vars = {"module": "aux-var"}

    node_round.process_optim_aux_var()

    plan_with_optimizer.get_model_params.assert_called_once_with(
        only_trainable=False, exclude_buffers=False, local_params=None
    )
    plan_with_optimizer.filter_model_params_by_tags.assert_called_once_with(
        {"w": 1, "w_local": 2}, required_tags={"local"}
    )
    optimizer.restore_aux.assert_called_once_with(
        {"module": "aux-var"}, {"w": 1, "w_local": 2}, ["w_local"]
    )
    optimizer.set_aux.assert_called_once_with(optimizer.restore_aux.return_value)


def test_no_aux_vars_received_leaves_the_optimizer(node_round, plan_with_optimizer):
    node_round.process_optim_aux_var()

    plan_with_optimizer.optimizer().optimizer.set_aux.assert_not_called()


@pytest.mark.parametrize("method, set_aux_calls", [("restore_aux", 0), ("set_aux", 1)])
def test_optimizer_failing_on_aux_vars_raised(
    node_round, plan_with_optimizer, method, set_aux_calls
):
    optimizer = plan_with_optimizer.optimizer().optimizer
    getattr(optimizer, method).side_effect = FedbiomedOptimizerError("boom")
    node_round.aux_vars = {"module": "aux-var"}

    with pytest.raises(FedbiomedOptimizerError, match="boom"):
        node_round.process_optim_aux_var()
    assert optimizer.set_aux.call_count == set_aux_calls


def test_aux_vars_refused_without_base_optimizer(node_round, plan_with_optimizer):
    plan_with_optimizer.optimizer.return_value = None
    node_round.aux_vars = {"module": "aux-var"}

    with pytest.raises(FedbiomedRoundError, match="does not hold a BaseOptimizer"):
        node_round.process_optim_aux_var()
    with pytest.raises(FedbiomedRoundError, match="does not hold a BaseOptimizer"):
        node_round.collect_optim_aux_var()


def test_aux_vars_need_a_declearn_optimizer(node_round, plan_with_optimizer):
    """Received ones are refused, none are collected."""
    plan_with_optimizer.optimizer().optimizer = MagicMock()
    node_round.aux_vars = {"module": "aux-var"}

    with pytest.raises(FedbiomedRoundError, match="does not manage a compatible"):
        node_round.process_optim_aux_var()
    assert node_round.collect_optim_aux_var() == {}


def test_several_aux_var_modules_refused_with_secagg(
    node_round, node_db_path, plan_with_optimizer
):
    """Secure aggregation handles the auxiliary variables of one module only.

    They are refused before reaching the optimizer.
    """
    base_optimizer = plan_with_optimizer.optimizer()
    base_optimizer.count_nb_auxvar.return_value = 2
    options = _secagg_options(node_db_path, SecureAggregationSchemes.JOYE_LIBERT)
    node_round._secure_aggregation = SecaggRound(
        db=node_db_path, node_id="test-id", experiment_id="1234", **options
    )
    node_round.aux_vars = {"module": "aux-var"}

    with pytest.raises(FedbiomedRoundError, match="more than one `declearn` module"):
        node_round.process_optim_aux_var()
    base_optimizer.optimizer.restore_aux.assert_not_called()


def test_collected_aux_vars_exclude_local_weights(node_round, plan_with_optimizer):
    optimizer = plan_with_optimizer.optimizer().optimizer

    aux_vars = node_round.collect_optim_aux_var()

    assert aux_vars == optimizer.filter_aux.return_value
    optimizer.filter_aux.assert_called_once_with(
        optimizer.get_aux.return_value, ["w_local"]
    )


class _StatefulPlan(FakeDataPlan):
    """`FakeDataPlan` whose optimizer has a state and whose weights are persistent."""

    def __init__(self):
        super().__init__()
        self._optimizer.save_state.return_value = {"step": 1}

    def filter_model_params_by_tags(self, params, required_tags=None):
        return params


@pytest.mark.parametrize(
    "plan_type",
    [TrainingPlans.TorchTrainingPlan, TrainingPlans.SkLearnTrainingPlan],
    ids=["torch", "sklearn"],
)
def test_next_round_restores_the_state_of_the_previous_one(
    node_round, load_plan, mocker, plan_type
):
    """Optimizer state, persistent weights and testing samples are reloaded."""
    mocker.patch.object(_StatefulPlan, "type", return_value=plan_type)
    node_round.training_kwargs = {"test_ratio": 0.6}
    load_plan(_StatefulPlan())
    first = _run(node_round)
    testing_indexes = node_round._testing_indexes
    plan = load_plan(_StatefulPlan())

    second = _run(node_round, previous_state_id=first.state_id)

    assert first.success and second.success
    plan.optimizer().load_state.assert_called_once_with(
        {"step": 1}, load_from_state=True
    )
    assert node_round._persistent_model_weights == {"coefs": [1, 2, 3, 4]}
    assert node_round._testing_indexes == testing_indexes


def test_optimizer_state_failing_to_load_skipped(node_round, load_plan):
    """The round goes on with the optimizer's default state."""
    load_plan(_StatefulPlan())
    first = _run(node_round)
    plan = load_plan(_StatefulPlan())
    plan.optimizer().load_state.side_effect = FedbiomedOptimizerError("boom")

    assert _run(node_round, previous_state_id=first.state_id).success


def test_unreadable_previous_state_replied(node_round, load_plan):
    """Details stay on the node."""
    load_plan(_StatefulPlan())
    first = _run(node_round)
    state = node_round._node_state_manager.get("1234", first.state_id)
    os.remove(state["persistent_model_weights"]["state_path"])

    reply = _run(node_round, previous_state_id=first.state_id)

    assert (reply.success, reply.msg) == (False, "Can't read previous node state.")


def test_round_state_without_optimizer_state_nor_persistent_weights(
    node_round, load_plan
):
    """The next round starts without persistent weights."""
    first = _run(node_round)
    state = node_round._node_state_manager.get("1234", first.state_id)

    second = _run(node_round, previous_state_id=first.state_id)

    assert state["optimizer_state"] is None
    assert state["persistent_model_weights"] is None
    assert state["random_state"]["random_seed"] == 42
    assert second.success
    assert node_round._persistent_model_weights == {}


def test_round_state_saved_to_files_and_database(node_round, plan_with_optimizer):
    """Persistent weights are saved under the names they had before privacy renaming."""
    plan_with_optimizer.optimizer().save_state.return_value = {"step": 1}
    dp_controller = plan_with_optimizer.get_dp_controller.return_value
    dp_controller.rename_params.return_value = ({"w": 1}, {"w": "_module.w"})
    plan_with_optimizer.filter_model_params_by_tags.return_value = {"w": 1}
    node_round.initialize_arguments()
    node_round.testing_arguments = {"test_ratio": 0.1}
    node_round._testing_indexes = {"training_index": [1, 2], "testing_index": [3]}

    state = node_round._save_round_state()

    plan_with_optimizer.filter_model_params_by_tags.assert_called_once_with(
        params={"w": 1}, required_tags={"persistent"}
    )
    assert Serializer.load(state["persistent_model_weights"]["state_path"]) == {"w": 1}
    assert state["testing_dataset"] == {
        "training_index": [1, 2],
        "testing_index": [3],
        "test_ratio": 0.1,
    }
    state_manager = node_round._node_state_manager
    assert state_manager.get("1234", state_manager.state_id) == state


@pytest.mark.parametrize(
    "training, new_state", [(True, True), (False, False)], ids=["training", "testing"]
)
def test_round_initialization_prepares_its_state(node_round, training, new_state):
    """Only a training round has a new state."""
    node_round.training = training

    node_round.initialize_arguments(previous_state_id="state-1")

    assert node_round._node_state_manager.previous_state_id == "state-1"
    assert (node_round._node_state_manager.state_id is not None) is new_state


@pytest.mark.parametrize(
    "persistent, expected",
    [
        ({"a": 100, "c": 300}, {"a": 100, "b": 2, "c": 30, "d": 40}),
        (None, {"a": 1, "b": 2, "c": 30, "d": 40}),
    ],
    ids=["persistent weights saved", "first round"],
)
def test_full_params_reconstructed(node_round, persistent, expected):
    """Researcher weights win, then persistent ones, then the initial ones.

    `a` is local and persistent, `b` local only, `c` persistent only, `d` global.
    """
    initial = {"a": 1, "b": 2, "c": 3, "d": 4}
    received = {"c": 30, "d": 40}

    full_params = node_round._reconstruct_full_params(initial, received, persistent)
    assert full_params == expected


@pytest.fixture
def saved_random_state(tmp_path):
    """Random state file of a previous round, and the first draw it gives.

    The global random state is put back after the test.
    """
    global_state = get_random_state()
    seed_all(123)
    path = str(tmp_path / "random_state")
    Serializer.dump(get_random_state(), path=path)
    yield path, np.random.rand()
    set_random_state(global_state)


def _previous_state(tmp_path, node_db_path, entries):
    """ID of a previous round's state holding `entries`."""
    previous = NodeStateManager(str(tmp_path), "test-id", node_db_path)
    previous.initialize()
    return previous.add("1234", entries)


def _seeded_draw():
    """First draw of a node seeded from the experiment seed and its ID."""
    seed_all(derive_seed(42, "test-id"))
    return np.random.rand()


def test_random_state_of_the_same_seed_restored(
    node_round, tmp_path, node_db_path, saved_random_state
):
    path, restored_draw = saved_random_state
    random_state = {"random_seed": 42, "state_path": path}
    node_round.initialize_arguments(
        previous_state_id=_previous_state(
            tmp_path, node_db_path, {"random_state": random_state}
        )
    )

    node_round._set_random_state()

    assert np.random.rand() == restored_draw


@pytest.mark.parametrize(
    "previous_state", [False, True], ids=["first round", "no random state"]
)
def test_round_without_random_state_seeded(
    node_round, tmp_path, node_db_path, saved_random_state, previous_state
):
    """The node is seeded from the experiment seed and its ID."""
    previous_state_id = (
        _previous_state(tmp_path, node_db_path, {}) if previous_state else None
    )
    node_round.initialize_arguments(previous_state_id=previous_state_id)
    seeded_draw = _seeded_draw()

    node_round._set_random_state()

    assert np.random.rand() == seeded_draw


@pytest.mark.parametrize(
    "random_seed, state_file",
    [(7, "random_state"), (42, "missing"), (42, "corrupted")],
    ids=["other seed", "missing file", "corrupted file"],
)
def test_unusable_random_state_replaced_by_seeding(
    node_round, tmp_path, node_db_path, saved_random_state, random_seed, state_file
):
    """The node is seeded from the experiment seed and its ID."""
    (tmp_path / "corrupted").write_bytes(b"not a random state")
    random_state = {
        "random_seed": random_seed,
        "state_path": str(tmp_path / state_file),
    }
    node_round.initialize_arguments(
        previous_state_id=_previous_state(
            tmp_path, node_db_path, {"random_state": random_state}
        )
    )
    seeded_draw = _seeded_draw()

    node_round._set_random_state()

    assert np.random.rand() == seeded_draw


class _DlpSamples(DataLoadingPlanMixin, FakeSamples):
    """`FakeSamples` taking the data loading plan it is loaded with."""

    def __init__(self):
        DataLoadingPlanMixin.__init__(self)

    def load(self, root, to_format, dlp=None, **kwargs):
        if dlp is not None:
            self.set_dlp(dlp)

    @staticmethod
    def get_dataset_type():
        return DatasetTypes.CUSTOM


class _DlpPlan(FakeDataPlan):
    """`FakeDataPlan` training on `_DlpSamples`."""

    def __init__(self):
        super().__init__()
        self.dataset = _DlpSamples()

    def training_data(self):
        return DataManager(dataset=self.dataset)


@pytest.mark.parametrize(
    "dlp, item",
    [
        (None, "orig-value"),
        (
            DataLoadingPlan(
                {LoadingBlockTypesForTesting.MODIFY_GETITEM: ModifyGetItemDP()}
            ),
            "modified-value",
        ),
    ],
    ids=["no data loading plan", "data loading plan"],
)
def test_data_loading_plan_applied_to_the_dataset(node_round, dlp, item):
    node_round._dlp_and_loading_block_metadata = dlp.serialize() if dlp else None
    node_round.training_plan = _DlpPlan()
    node_round.initialize_arguments()

    node_round._split_train_and_test_data()

    dataset = node_round.training_plan.dataset
    modify_getitem = LoadingBlockTypesForTesting.MODIFY_GETITEM
    assert dataset.apply_dlb("orig-value", modify_getitem) == item


class _ArgumentsPlan(FakeDataPlan):
    """`FakeDataPlan` whose `training_data` wrongly takes an argument."""

    def training_data(self, batch_size):
        return super().training_data()


def test_training_data_taking_arguments_refused(node_round):
    """The error names the argument."""
    node_round.training_plan = _ArgumentsPlan()
    node_round.initialize_arguments()

    with pytest.raises(FedbiomedRoundError, match="has failed.*'batch_size'"):
        node_round._split_train_and_test_data()


@pytest.mark.parametrize(
    "owner, attribute, patch, error",
    [
        (FakeDataPlan, "training_data", {"return_value": []}, "return an object"),
        (FakeDataPlan, "type", {"return_value": "unknown"}, "loading data manager"),
        (FakeSamples, "load", {"side_effect": Exception}, "dataset initialization"),
    ],
    ids=["no data manager", "unknown plan type", "dataset failing"],
)
def test_unusable_training_data_refused(
    node_round, mocker, owner, attribute, patch, error
):
    mocker.patch.object(owner, attribute, **patch)
    node_round.training_plan = FakeDataPlan()
    node_round.initialize_arguments()

    with pytest.raises(FedbiomedError, match=error):
        node_round._split_train_and_test_data()
