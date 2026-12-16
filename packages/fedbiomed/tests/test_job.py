import os
import shutil
import tempfile
import unittest
from unittest.mock import MagicMock, call, create_autospec, patch

import pytest
from fedbiomed.common.constants import (
    HarmonizationStep,
    PreprocType,
    TrainingPlanApprovalStatus,
)
from fedbiomed.common.message import (
    ErrorMessage,
    PreprocReply,
    TrainingPlanStatusReply,
    TrainReply,
)
from fedbiomed.common.optimizers import AuxVar, EncryptedAuxVar
from fedbiomed.common.training_args import TrainingArgs
from fedbiomed.common.training_plans import BaseTrainingPlan
from fedbiomed.researcher.config import config
from fedbiomed.researcher.datasets import FederatedDataset
from fedbiomed.researcher.federated_workflows.jobs import (
    Job,
    PreprocRequestJob,
    TrainingJob,
    TrainingPlanApproveJob,
    TrainingPlanCheckJob,
)
from fedbiomed.researcher.requests import DiscardOnTimeout, Requests
from testsupport.fake_training_plan import FakeTorchTrainingPlan


class TestJob(unittest.TestCase):
    """Tests Job class and all of its subclasses"""

    def setUp(self):
        self.patch_serializer = patch("fedbiomed.common.serializer.Serializer")
        self.mock_serializer = self.patch_serializer.start()

        self.request_mock = MagicMock(spec=Requests)
        self.federated_request_mock = MagicMock()
        self.request_mock.send.return_value.__enter__.return_value = (
            self.federated_request_mock
        )

        # Globally create mock for Model and FederatedDataset
        self.model = create_autospec(BaseTrainingPlan, instance=False)
        self.fds = MagicMock(spec=FederatedDataset)
        self.fds.data = MagicMock(return_value={})
        self.model = FakeTorchTrainingPlan
        self.model.save_code = MagicMock()

    def tearDown(self) -> None:
        self.patch_serializer.stop()

        # Remove if there is dummy model file
        tmp_dir = os.path.join(config.vars["TMP_DIR"], "tmp_models")
        if os.path.isdir(tmp_dir):
            shutil.rmtree(tmp_dir)

        super().tearDown()

    def test_job_01_base_job(self):
        class MinimalJob(Job):
            def execute():
                pass

        nodes = MagicMock(spec=list)
        job = MinimalJob(
            requests=MagicMock(),
            researcher_id="test-id",
            nodes=nodes,
        )
        self.assertTrue(
            isinstance(job._nodes, list) and len(job._nodes) == 0
        )  # nodes must be empty list by default

        # Job can take nodes as arguments
        mynodes = ["first-node", "second-node"]
        job = MinimalJob(
            requests=MagicMock(),
            researcher_id="test-id",
            nodes=mynodes,
        )
        self.assertTrue(all(x == y for x, y in zip(job._nodes, mynodes, strict=True)))

        # use and check timer
        with job.RequestTimer(mynodes) as t1:
            pass

        for node in mynodes:
            self.assertTrue(node in t1)
            self.assertTrue(isinstance(t1[node], float))
            self.assertAlmostEqual(t1[node], 0, delta=10**-3)

        # use and check getters
        n = job.nodes
        self.assertEqual(n, mynodes)

        r = job.requests
        # need to access the private member
        self.assertEqual(r, job._reqs)

    @patch(
        "fedbiomed.researcher.federated_workflows._training_plan_workflow.uuid.uuid4",
        return_value="UUID",
    )
    def test_job_02_training_job_successful(self, mock_uuid):
        # Initializing a training plan instance via Job must call:
        # 1) the training plan's default constructor
        # 2) training plan's post init
        mock_tp_class = MagicMock()
        mock_tp_class.return_value = MagicMock(spec=BaseTrainingPlan)
        mock_tp_class.__name__ = "mock_tp_class"

        mock_tp = mock_tp_class()
        mock_tp.local_params = None
        mock_tp.get_model_params.return_value = MagicMock(spec=dict)
        mock_tp.source.return_value = MagicMock(spec=str)

        fake_node_state_ids = {"alice": "alide_nsid", "bob": "bob_nsid"}

        optim_aux_vars = [
            None,
            {"module": create_autospec(AuxVar, instance=True)},
        ]
        for optim_aux_var in optim_aux_vars:
            for do_training in [True, False]:
                # initialize TrainingJob
                with tempfile.TemporaryDirectory() as fp:
                    job = TrainingJob(
                        requests=self.request_mock,
                        researcher_id="test-id",
                        experiment_id="some_id",
                        round_=1,
                        training_plan=mock_tp,
                        training_args=TrainingArgs({}, only_required=False),
                        random_seed=42,
                        model_args=None,
                        data=self.fds,  # mocked FederatedDataset class
                        nodes_state_ids=fake_node_state_ids,
                        nodes=["alice", "bob"],
                        aggregator_args={},
                        do_training=do_training,
                        optim_aux_var=optim_aux_var,
                        keep_files_dir=fp,
                    )

                    # Calling execute() must:
                    # 1) call the `Requests.send` function to initiate training on the nodes
                    # 2) return the properly formatted replies
                    #
                    # job._nodes = ['alice', 'bob']
                    self.fds.data = MagicMock(
                        return_value={
                            "alice": {"dataset_id": "alice_data"},
                            "bob": {"dataset_id": "bob_data"},
                        }
                    )

                    self.federated_request_mock.errors.return_value = {}
                    self.federated_request_mock.replies.return_value = {
                        "alice": TrainReply(
                            **self._get_train_reply(
                                "alice",
                                self.fds.data()["alice"]["dataset_id"],
                                {"module": "params_alice"},
                            )
                        ),
                        "bob": TrainReply(
                            **self._get_train_reply(
                                "bob",
                                self.fds.data()["bob"]["dataset_id"],
                                {"module": "params_bob"},
                            )
                        ),
                    }
                    with patch("time.perf_counter") as mock_perf_counter:
                        mock_perf_counter.return_value = 0
                        self.request_mock.send.reset_mock()
                        training_replies, aux_vars = job.execute()

                    # Following line tests if aux_vars from training replies extracted correctly
                    # aux_vars are set only if training is done
                    if do_training:
                        self.assertDictEqual(
                            aux_vars,
                            {
                                "alice": {"module": "params_alice"},
                                "bob": {"module": "params_bob"},
                            },
                        )
                    else:
                        self.assertEqual(aux_vars, {})

                    self._assert_train_request_sent(
                        mock_tp=mock_tp,
                        nodes_state_ids=fake_node_state_ids,
                        data=self.fds.data(),
                        do_training=do_training,
                        optim_aux_var=optim_aux_var,
                    )

                    # populate expected replies
                    expected_replies = {}
                    for (
                        node_id,
                        r,
                    ) in self.federated_request_mock.replies.return_value.items():
                        expected_replies.update(
                            {
                                node_id: {
                                    **r.get_dict(),
                                    "params_path": os.path.join(
                                        job._keep_files_dir,
                                        f"params_{node_id}_{mock_uuid.return_value}.mpk",
                                    ),
                                }
                            }
                        )
                    self.assertDictEqual(training_replies, expected_replies)

    @patch(
        "fedbiomed.researcher.federated_workflows._training_plan_workflow.uuid.uuid4",
        return_value="UUID",
    )
    def test_job_03_training_job_failed(self, mock_uuid):
        # Initializing a training plan instance via Job must call:
        # 1) the training plan's default constructor
        # 2) training plan's post init
        mock_tp_class = MagicMock()
        mock_tp_class.return_value = MagicMock(spec=BaseTrainingPlan)
        mock_tp_class.__name__ = "mock_tp_class"

        mock_tp = mock_tp_class()
        mock_tp.local_params = None
        mock_tp.get_model_params.return_value = MagicMock(spec=dict)
        mock_tp.source.return_value = MagicMock(spec=str)

        fake_node_state_ids = {"alice": "alide_nsid", "bob": "bob_nsid"}
        error_status_all = [
            {
                "alice": True,
                "bob": True,
            },
            {
                "alice": False,
                "bob": True,
            },
            {
                "alice": True,
                "bob": False,
            },
            {
                "alice": False,
                "bob": False,
            },
        ]
        success_status_all = [
            {
                "alice": True,
                "bob": False,
            },
            {
                "alice": False,
                "bob": True,
            },
            {
                "alice": False,
                "bob": False,
            },
        ]
        aux_var_return = {
            "alice": {"module": "params_alice"},
            "bob": {"module": "params_bob"},
        }

        # Test all cases with error or with an unsuccessful training reply
        for error_status in error_status_all:
            for success_status in success_status_all:
                # initialize TrainingJob
                with tempfile.TemporaryDirectory() as fp:
                    job = TrainingJob(
                        researcher_id="test-id",
                        requests=self.request_mock,
                        experiment_id="some_id",
                        round_=1,
                        training_plan=mock_tp,
                        training_args=TrainingArgs({}, only_required=False),
                        random_seed=42,
                        model_args=None,
                        data=self.fds,  # mocked FederatedDataset class
                        nodes_state_ids=fake_node_state_ids,
                        nodes=["alice", "bob"],
                        aggregator_args={},
                        do_training=True,
                        optim_aux_var={},
                        keep_files_dir=fp,
                    )

                    # Calling execute() must:
                    # 1) call the `Requests.send` function to initiate training on the nodes
                    # 2) return the properly formatted replies
                    #
                    # job._nodes = ['alice', 'bob']
                    self.fds.data = MagicMock(
                        return_value={
                            "alice": {"dataset_id": "alice_data"},
                            "bob": {"dataset_id": "bob_data"},
                        }
                    )

                    # REplies / errors depend on tested scenario
                    err = {}
                    ret = {}
                    for node in ["alice", "bob"]:
                        if not error_status[node]:
                            ret[node] = TrainReply(
                                **self._get_train_reply(
                                    node,
                                    self.fds.data()[node]["dataset_id"],
                                    aux_var_return[node],
                                    success=success_status[node],
                                )
                            )
                        else:
                            err[node] = ErrorMessage(**self._get_error_message(node))
                    self.federated_request_mock.replies.return_value = ret
                    self.federated_request_mock.errors.return_value = err

                    # Execute the payload
                    with patch("time.perf_counter") as mock_perf_counter:
                        mock_perf_counter.return_value = 0
                        self.request_mock.send.reset_mock()
                        training_replies, aux_vars = job.execute()

                    # Following line tests if aux_vars from training replies extracted correctly
                    # aux_vars are set only if training is done
                    expected_aux_vars = {}
                    for node in ["alice", "bob"]:
                        if not error_status[node]:
                            expected_aux_vars[node] = aux_var_return[node]
                    self.assertDictEqual(aux_vars, expected_aux_vars)

                    self._assert_train_request_sent(
                        mock_tp=mock_tp,
                        nodes_state_ids=fake_node_state_ids,
                        data=self.fds.data(),
                        do_training=True,
                        optim_aux_var={},
                    )

                    # populate expected replies
                    expected_replies = {}
                    for (
                        node_id,
                        r,
                    ) in self.federated_request_mock.replies.return_value.items():
                        if not error_status[node_id]:
                            expected_replies.update(
                                {
                                    node_id: {
                                        **r.get_dict(),
                                        **(
                                            {
                                                "params_path": os.path.join(
                                                    job._keep_files_dir,
                                                    f"params_{node_id}_{mock_uuid.return_value}.mpk",
                                                )
                                            }
                                            if success_status[node_id]
                                            else {}
                                        ),
                                    }
                                }
                            )
                    self.assertDictEqual(training_replies, expected_replies)

                    # minimal: check errors were recovered (no very significant test)
                    self.federated_request_mock.errors.assert_called_once()
                    self.federated_request_mock.reset_mock()

    @patch(
        "fedbiomed.researcher.federated_workflows.jobs."
        "_training_plan_approval_job.DiscardOnTimeout"
    )
    def test_job_04_training_plan_approve_job(self, mock_policy_dot):
        _ = MagicMock(spec=DiscardOnTimeout)

        mock_tp_class = MagicMock()
        mock_tp_class.return_value = MagicMock(spec=BaseTrainingPlan)
        mock_tp_class.__name__ = "mock_tp_class"

        mock_tp = mock_tp_class()
        mock_tp.local_params = None
        mock_tp.get_model_params.return_value = MagicMock(spec=dict)
        mock_tp.source.return_value = MagicMock(spec=str)

        success_status_all = [
            {"alice": True, "bob": True},
            {"alice": True, "bob": False},
            {"alice": False, "bob": True},
            {"alice": False, "bob": False},
        ]

        for success_status in success_status_all:
            # initialize TrainingJob
            with tempfile.TemporaryDirectory() as _fp:
                job = TrainingPlanApproveJob(
                    researcher_id="test-id",
                    requests=self.request_mock,
                    training_plan=mock_tp,
                    description="my test TP",
                    nodes=["alice", "bob"],
                )

                # prepare mocked node answers
                self.request_mock.training_plan_approve.reset_mock()
                self.request_mock.training_plan_approve.return_value = success_status

                # execute the tested payload
                with patch("time.perf_counter") as mock_perf_counter:
                    mock_perf_counter.return_value = 0
                    approval_replies = job.execute()

                # check call of message sending to nodes
                self.request_mock.training_plan_approve.assert_called_once_with(
                    mock_tp,
                    "my test TP",
                    ["alice", "bob"],
                    job._policies,
                )

                # check received the expected answers
                self.assertDictEqual(
                    approval_replies,
                    self.request_mock.training_plan_approve.return_value,
                )

    @patch(
        "fedbiomed.researcher.federated_workflows."
        "jobs._training_plan_approval_job.DiscardOnTimeout"
    )
    def test_job_05_training_plan_check_job(self, mock_policy_dot):
        _ = MagicMock(spec=DiscardOnTimeout)

        mock_tp_class = MagicMock()
        mock_tp_class.return_value = MagicMock(spec=BaseTrainingPlan)
        mock_tp_class.__name__ = "mock_tp_class"

        mock_tp = mock_tp_class()
        mock_tp.local_params = None
        mock_tp.get_model_params.return_value = MagicMock(spec=dict)
        mock_tp.source.return_value = MagicMock(spec=str)

        error_status_all = [
            {"alice": True, "bob": True},
            {"alice": True, "bob": False},
            {"alice": False, "bob": True},
            {"alice": False, "bob": False},
        ]

        success_status_all = [
            {"alice": True, "bob": True},
            {"alice": True, "bob": False},
            {"alice": False, "bob": True},
            {"alice": False, "bob": False},
        ]

        # test for a matrx of cases / scenarios
        for error_status in error_status_all:
            for approval_obligation in [True, False]:
                for success_status in success_status_all:
                    for alice_approval_status in TrainingPlanApprovalStatus:
                        for bob_approval_status in TrainingPlanApprovalStatus:
                            # initialize TrainingJob
                            with tempfile.TemporaryDirectory() as _fp:
                                job = TrainingPlanCheckJob(
                                    researcher_id="test-id",
                                    requests=self.request_mock,
                                    experiment_id="any_unused_id",
                                    training_plan=mock_tp,
                                    nodes=["alice", "bob"],
                                )

                                err = {}
                                ret = {}
                                approval_status = {
                                    "alice": alice_approval_status,
                                    "bob": bob_approval_status,
                                }

                                self.federated_request_mock.errors.return_value = {}
                                self.federated_request_mock.replies.return_value = {
                                    "alice": TrainingPlanStatusReply(
                                        **self._get_status_reply(
                                            mock_tp,
                                            "alice",
                                            success_status["alice"],
                                            approval_obligation,
                                            alice_approval_status.value,
                                        )
                                    ),
                                    "bob": TrainingPlanStatusReply(
                                        **self._get_status_reply(
                                            mock_tp,
                                            "bob",
                                            success_status["bob"],
                                            approval_obligation,
                                            bob_approval_status.value,
                                        )
                                    ),
                                }
                                for node in ["alice", "bob"]:
                                    if error_status[node]:
                                        err[node] = ErrorMessage(
                                            **self._get_error_message(node)
                                        )
                                    else:
                                        ret[node] = TrainingPlanStatusReply(
                                            **self._get_status_reply(
                                                mock_tp,
                                                node,
                                                success_status[node],
                                                approval_obligation,
                                                approval_status[node].value,
                                            )
                                        )

                                self.federated_request_mock.errors.return_value = err
                                self.federated_request_mock.replies.return_value = ret

                                # execute tested payload
                                with patch("time.perf_counter") as mock_perf_counter:
                                    mock_perf_counter.return_value = 0
                                    self.request_mock.send.reset_mock()
                                    check_replies = job.execute()

                                # checks
                                self._assert_training_plan_status_request_sent(
                                    mock_tp=mock_tp,
                                    policies=job._policies,
                                )

                                self.assertDictEqual(
                                    check_replies,
                                    self.federated_request_mock.replies.return_value,
                                )

    def test_job_06_training_job_encrypted_aux_var(self):
        """Test that (mock) encrypted auxiliary variables are properly parsed."""
        # Set up a mock TrainingPlan.
        mock_tp = create_autospec(spec=BaseTrainingPlan, instance=True)
        mock_tp.get_model_params.return_value = MagicMock(spec=dict)
        mock_tp.source.return_value = MagicMock(spec=str)
        mock_tp.local_params = None
        # Set up stub node state ids.
        fake_node_state_ids = {"node-1": "node-1_nsid", "node-2": "node-2_nsid"}
        # Set up a mock dataset.
        self.fds.data = MagicMock(
            return_value={
                "node-1": {"dataset_id": "node-1_data"},
                "node-2": {"dataset_id": "node-2_data"},
            }
        )
        self.federated_request_mock.errors.return_value = {}
        # Patch train replies to mock encrypted optimizer auxiliary variables.
        reply_1 = self._get_train_reply(
            "node-1",
            self.fds.data()["node-1"]["dataset_id"],
            optim_aux_var={"mock": "node-1"},  # mock encrypted dump
        )
        reply_1["encrypted"] = True
        reply_2 = self._get_train_reply(
            "node-2",
            self.fds.data()["node-2"]["dataset_id"],
            optim_aux_var={"mock": "node-2"},  # mock encrypted dump
        )
        reply_2["encrypted"] = True
        self.federated_request_mock.replies.return_value = {
            "node-1": TrainReply(**reply_1),
            "node-2": TrainReply(**reply_2),
        }
        # Set up mock EncryptedAuxVar instances.
        aux_var_1 = create_autospec(EncryptedAuxVar, instance=True)
        aux_var_2 = create_autospec(EncryptedAuxVar, instance=True)
        # Instantiate and execute a Job, mocking most operations.
        with tempfile.TemporaryDirectory() as fp:
            job = TrainingJob(
                researcher_id="test-id",
                requests=self.request_mock,
                experiment_id="experiment_id",
                round_=1,
                training_plan=mock_tp,
                training_args=TrainingArgs({}, only_required=False),
                random_seed=42,
                model_args=None,
                data=self.fds,  # mocked FederatedDataset class
                nodes_state_ids=fake_node_state_ids,
                nodes=["node-1", "node-2"],
                aggregator_args={},
                do_training=True,
                optim_aux_var=None,
                keep_files_dir=fp,
            )
            with patch(
                "fedbiomed.common.optimizers.EncryptedAuxVar.from_dict",
                side_effect=[aux_var_1, aux_var_2],
            ) as patch_encrypted_auxvar_from_dict:
                with patch("time.perf_counter") as mock_perf_counter:
                    mock_perf_counter.return_value = 0
                    _, aux_var = job.execute()
        # Verify that output auxiliary variables match expectations.
        expected = {"node-1": aux_var_1, "node-2": aux_var_2}
        assert aux_var == expected
        # self.assertDictEqual(aux_var, expected)
        # Verify that expected calls occurred.
        patch_encrypted_auxvar_from_dict.assert_has_calls(
            [call(reply_1["optim_aux_var"]), call(reply_2["optim_aux_var"])]
        )

    def test_job_07_preproc_request_job_success(self):
        """PreprocRequestJob execute success case"""

        # 1.prepare

        self.fds.data = MagicMock(
            return_value={
                "alice": {"dataset_id": "alice_data"},
                "bob": {"dataset_id": "bob_data"},
            }
        )

        _researcher_id = "researcher_123"
        _experiment_id = "experiment_123"

        errors = {}
        self.federated_request_mock.errors.return_value = errors
        replies = {
            "alice": PreprocReply(
                **{
                    "researcher_id": _researcher_id,
                    "experiment_id": _experiment_id,
                    "node_id": "alice",
                    "node_name": "alice-name",
                    "msg": "any dummy message from alice",
                    "preproc_output": {"a": 1},
                    "state_id": "state_alice_new",
                }
            ),
            "bob": PreprocReply(
                **{
                    "researcher_id": _researcher_id,
                    "experiment_id": _experiment_id,
                    "node_id": "bob",
                    "node_name": "bob-name",
                    "msg": "any dummy message from bob",
                    "preproc_output": {"b": 2},
                    "state_id": "state_bob_new",
                }
            ),
        }
        self.federated_request_mock.replies.return_value = replies

        # 2. test

        preproc_request_job = PreprocRequestJob(
            researcher_id=_researcher_id,
            requests=self.request_mock,
            nodes=["alice", "bob"],
            experiment_id="experiment_123",
            preproc_type=PreprocType.FEDCOMBAT,
            preproc_step=HarmonizationStep.STANDARDIZE,
            preproc_id="preproc_123",
            federated_dataset=self.fds,
            preproc_args={"a": 1},
            preproc_args_nodes={"alice": {"a": 1}, "bob": {"b": 2}},
            state_id={"alice": "state_alice"},
        )

        job_replies = preproc_request_job.execute()

        # 3. check

        self.request_mock.send.assert_called_once()
        self.assertDictEqual(job_replies, replies)
        self.federated_request_mock.errors.assert_called_once()
        self.federated_request_mock.errors.assert_return_value = errors
        self.federated_request_mock.reset_mock()

    def test_job_08_preproc_request_job_failure(self):
        """PreprocRequestJob execute failure case"""

        # 1.prepare

        self.fds.data = MagicMock(
            return_value={
                "alice": {"dataset_id": "alice_data"},
                "bob": {"dataset_id": "bob_data"},
            }
        )

        _researcher_id = "researcher_123"
        _experiment_id = "experiment_123"

        replies = {}
        errors = {
            "alice": ErrorMessage(
                **{
                    "researcher_id": _researcher_id,
                    "node_id": "alice",
                    "node_name": "alice-name",
                    "errnum": "dummy error num alice",
                    "extra_msg": "dummy extra msg alice",
                }
            ),
            "bob": ErrorMessage(
                **{
                    "researcher_id": _researcher_id,
                    "node_id": "bob",
                    "node_name": "bob-name",
                    "errnum": "dummy error num bob",
                    "extra_msg": "dummy extra msg bob",
                }
            ),
        }
        self.federated_request_mock.errors.return_value = errors
        self.federated_request_mock.replies.return_value = replies

        # 2. test

        preproc_request_job = PreprocRequestJob(
            researcher_id=_researcher_id,
            requests=self.request_mock,
            nodes=["alice", "bob"],
            experiment_id="experiment_123",
            preproc_type=PreprocType.FEDCOMBAT,
            preproc_step=HarmonizationStep.STANDARDIZE,
            preproc_id="preproc_123",
            federated_dataset=self.fds,
            preproc_args={"a": 1},
            preproc_args_nodes={"alice": {"a": 1}, "bob": {"b": 2}},
            state_id={"alice": "state_alice"},
        )

        job_replies = preproc_request_job.execute()

        # 3. check

        self.request_mock.send.assert_called_once()
        self.assertDictEqual(job_replies, {})
        self.federated_request_mock.errors.assert_called_once()
        self.federated_request_mock.errors.assert_return_value = errors
        self.federated_request_mock.reset_mock()

    def _assert_train_request_sent(
        self,
        mock_tp,
        nodes_state_ids,
        data,
        do_training,
        optim_aux_var,
    ):
        self.request_mock.send.assert_called_once()
        messages, nodes, policies = self.request_mock.send.call_args.args

        self.assertIsInstance(nodes, list)
        self.assertEqual([], policies)
        self.assertEqual({"alice", "bob"}, set(messages.keys()))

        for node_id in ["alice", "bob"]:
            message = messages[node_id].get_dict()
            for key, value in {
                "researcher_id": "test-id",
                "experiment_id": "some_id",
                "training": do_training,
                "model_args": {},
                "round": 1,
                "random_seed": 42,
                "training_plan": mock_tp.source(),
                "training_plan_class": mock_tp.__class__.__name__,
                "params": mock_tp.get_model_params.return_value,
                "secagg_arguments": {},
                "aggregator_args": {},
                "optim_aux_var": optim_aux_var,
                "state_id": nodes_state_ids[node_id],
                "dataset_id": data[node_id]["dataset_id"],
            }.items():
                self.assertIn(key, message)
                self.assertEqual(value, message[key])

    def _assert_training_plan_status_request_sent(self, mock_tp, policies):
        self.request_mock.send.assert_called_once()
        message, nodes = self.request_mock.send.call_args.args

        self.assertIsInstance(nodes, list)
        self.assertEqual(policies, self.request_mock.send.call_args.kwargs["policies"])
        for key, value in {
            "researcher_id": "test-id",
            "experiment_id": "any_unused_id",
            "training_plan": mock_tp.source(),
        }.items():
            self.assertIn(key, message.get_dict())
            self.assertEqual(value, message.get_dict()[key])

    def _get_train_reply(self, node_id, dataset_id, optim_aux_var, success=True):
        return {
            "request_id": "this_request",
            "researcher_id": "test-id",
            "experiment_id": "some_id",
            "success": success,
            "node_id": node_id,
            "node_name": "test-node",
            "dataset_id": dataset_id,
            "timing": {"rtime_total": 0},
            "msg": "",
            "state_id": None,
            "sample_size": None,
            "encrypted": False,
            "params": None,
            "optimizer_args": None,
            "optim_aux_var": optim_aux_var,
            "encryption_factor": None,
        }

    def _get_error_message(self, node_id):
        return {
            "request_id": "this_request",
            "researcher_id": "test-id",
            "node_id": node_id,
            "node_name": "test-node",
            "errnum": "a dummy error",
            "extra_msg": "a dummy message",
        }

    def _get_status_reply(
        self,
        mock_tp,
        node_id,
        success=True,
        approval_obligation=True,
        status="the TP approval status",
    ):
        return {
            "request_id": "this_request",
            "researcher_id": "test-id",
            "node_id": node_id,
            "node_name": "test-node",
            "experiment_id": "some_id",
            "success": success,
            "approval_obligation": approval_obligation,
            "status": status,
            "msg": "my arbitrary message",
            "training_plan": mock_tp.source(),
            "training_plan_id": "12345",
        }


if __name__ == "__main__":  # pragma: no cover
    unittest.main()


@pytest.mark.parametrize("save", [False, True])
def test_training_reply_disk_storage(tmp_path, save):
    from fedbiomed.common.serializer import Serializer

    job = TrainingJob(
        researcher_id="researcher",
        requests=MagicMock(),
        nodes=["node"],
        experiment_id="experiment",
        round_=0,
        training_plan=MagicMock(),
        training_args=TrainingArgs({}, only_required=False),
        random_seed=42,
        model_args={},
        data=MagicMock(),
        nodes_state_ids={},
        aggregator_args={},
        keep_files_dir=str(tmp_path) if save else None,
    )
    params = {"weight": [1.0, 2.0]}
    reply = MagicMock(success=True)
    reply.params = params
    reply.get_dict.return_value = {"params": params, "success": True}
    result = job._get_training_results({"node": reply})["node"]
    assert result["params"] is params
    if save:
        assert Serializer.load(result["params_path"]) == params
        assert len(list(tmp_path.iterdir())) == 1
    else:
        assert "params_path" not in result
        assert not list(tmp_path.iterdir())
