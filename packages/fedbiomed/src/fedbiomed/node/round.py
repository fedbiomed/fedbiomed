# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

"""
implementation of Round class of the node component
"""

import os
import shutil
import tempfile
import time
import traceback
import uuid
from typing import Any, Dict, List, Optional, Tuple, Union

from fedbiomed.common import utils
from fedbiomed.common.constants import ErrorNumbers, TrainingPlanApprovalStatus
from fedbiomed.common.dataloadingplan import DataLoadingPlan
from fedbiomed.common.datamanager import DataManager
from fedbiomed.common.exceptions import (
    FedbiomedError,
    FedbiomedRoundError,
    FedbiomedSecureAggregationError,
    FedbiomedUserInputError,
)
from fedbiomed.common.logger import logger
from fedbiomed.common.message import TrainReply
from fedbiomed.common.optimizers import (
    AuxVar,
    BaseOptimizer,
    EncryptedAuxVar,
    Optimizer,
    flatten_auxvar_for_secagg,
)
from fedbiomed.common.serializer import Serializer
from fedbiomed.common.training_args import TrainingArgs
from fedbiomed.node.history_monitor import HistoryMonitor
from fedbiomed.node.node_state_manager import NodeStateFileName, NodeStateManager
from fedbiomed.node.secagg import SecaggRound
from fedbiomed.node.training_plan_security_manager import TrainingPlanSecurityManager


class Round:
    """
    This class represents the training part execute by a node in a given round
    """

    def __init__(
        self,
        root_dir: str,
        db: str,
        node_id: str,
        node_name: str,
        training_plan: str,
        training_plan_class: str,
        model_kwargs: dict,
        training_kwargs: dict,
        training: bool,
        dataset_entry: dict,
        params: str,
        experiment_id: str,
        researcher_id: str,
        history_monitor: HistoryMonitor,
        aggregator_args: Dict[str, Any],
        node_args: Dict,
        tp_security_manager: TrainingPlanSecurityManager,
        random_seed: int,
        round_number: int = 0,
        dlp_and_loading_block_metadata: Optional[Tuple[dict, List[dict]]] = None,
        aux_vars: Optional[Dict[str, AuxVar]] = None,
    ) -> None:
        """Constructor of the class

        Args:
            root_dir: Root fedbiomed directory where node instance files will be stored.
            db: Path to node database file.
            node_id: Node id
            node_name: Node name (Hospital name)
            training_plan: code of the training plan for this round
            training_plan_class: class name of the training plan
            model_kwargs: contains model args. Defaults to None.
            training_kwargs: contains training arguments. Defaults to None.
            training: whether to perform a model training or just to perform a validation check (model inferring)
            dataset_entry: dataset details to use in this round. It contains the dataset name, dataset's id,
                data path, its shape, its description... . Defaults to None.
            params: parameters of the model
            experiment_id: experiment id
            researcher_id: researcher id
            history_monitor: Sends real-time feed-back to end-user during training
            aggregator_args: Arguments managed by and shared with the
                researcher-side aggregator.
            node_args: command line arguments for node. Can include:
                - `gpu (bool)`: propose use a GPU device if any is available.
                - `gpu_num (Union[int, None])`: if not None, use the specified GPU device instead of default
                    GPU device if this GPU device is available.
                - `gpu_only (bool)`: force use of a GPU device if any available, even if researcher
                    doesn't request for using a GPU.
            tp_security_manager: Training plan security manager instance.
            random_seed: experiment random seed, from which the node derives its own seed.
            dlp_and_loading_block_metadata: Data loading plan to apply, or None if no DLP for this round.
            round_number: number of the iteration for this experiment
            aux_vars: Optional optimizer auxiliary variables.
        """
        self._node_id = node_id
        self._node_name = node_name
        self._db = db
        self._dir = root_dir

        self.dataset_entry = dataset_entry
        self.training_plan_source = training_plan
        self.training_plan_class = training_plan_class
        self.params = params
        self.experiment_id = experiment_id
        self.researcher_id = researcher_id
        self.history_monitor = history_monitor
        self.aggregator_args = aggregator_args
        self.aux_vars = aux_vars or {}
        self.node_args = node_args
        self.training = training
        self._dlp_and_loading_block_metadata = dlp_and_loading_block_metadata
        self.training_kwargs = training_kwargs
        self.model_arguments = model_kwargs

        # Class attributes
        self.tp_security_manager = tp_security_manager
        self.training_plan = None
        self.testing_arguments = None
        self.loader_arguments = None
        self.training_arguments = None
        self.split_arguments = None
        self._secure_aggregation = None
        self.is_test_data_shuffled: bool = False
        self._dataset_splitting: Dict = {}
        self._round = round_number
        self._random_seed = random_seed
        self._node_state_manager: NodeStateManager = NodeStateManager(
            self._dir, self._node_id, self._db
        )
        self._keep_files_dir = tempfile.mkdtemp()
        self._persistent_model_weights = None

    def __del__(self):
        """Removes the round's temporary files directory."""
        keep_files_dir = getattr(self, "_keep_files_dir", None)
        if keep_files_dir is not None:
            shutil.rmtree(keep_files_dir, ignore_errors=True)

    def _initialize_validate_training_arguments(self) -> Optional[Dict[str, Any]]:
        """Initialize and validate requested experiment/training arguments.

        Returns:
            A dictionary containing the error message if an error is triggered while parsing training and testing
            arguments, None otherwise.
        """
        try:
            self.training_arguments = TrainingArgs(
                self.training_kwargs, only_required=False
            )
            self.testing_arguments = self.training_arguments.testing_arguments()
            self.split_arguments = self.training_arguments.split_arguments()
            self.loader_arguments = self.training_arguments.loader_arguments()
        except FedbiomedUserInputError as e:
            return self._send_round_reply(success=False, message=repr(e))
        except Exception as e:
            msg = "Unexpected error while validating training argument"
            logger.debug(f"{msg}: {repr(e)}")
            return self._send_round_reply(
                success=False, message=f"{msg}. Please contact system provider"
            )

        return None

    def initialize_arguments(
        self, previous_state_id: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        """Initializes arguments for training and testing and the NodeStateManager, the latter handling
        Node state loading and saving.

        Args:
            previous_state_id: previous Node state id. Defaults to None (which is the state_id default value for the first Round).

        Returns:
            A dictionary containing the error message if an error is triggered while parsing training and testing
            arguments, None otherwise.

        !!! "Note"
            If secure aggregation is activated, model weights will be encrypted as well as the
            optimizer's auxiliary variables (only if the optimizer used is a `DeclearnOptimizer`).
        """
        # initialize Node State Manager
        self._node_state_manager.initialize(
            previous_state_id=previous_state_id, testing=not self.training
        )
        return self._initialize_validate_training_arguments()

    def run_model_training(
        self,
        tp_approval: bool,
        secagg_insecure_validation: bool,
        secagg_active: bool,
        force_secagg: bool,
        secagg_arguments: Union[Dict[str, Any], None] = None,
    ) -> TrainReply:
        """Runs one round of model training

        Args:
            tp_approval: True if training plan approval by node is requested
            secagg_insecure_validation: True if (potentially insecure) consistency check is enabled
            secagg_active: True if secure aggregation is enabled on node
            force_secagg: True is secure aggregation is mandatory on node
            secagg_arguments: arguments for secure aggregation, some are specific to the scheme

        Returns:
            Returns the corresponding node message, training reply instance
        """
        dataset_id = (
            self.dataset_entry.get("dataset_id")
            if isinstance(self.dataset_entry, dict)
            else None
        )
        dp_active = (
            self.training_arguments.get("dp_args") is not None
            if self.training_arguments is not None
            else None
        )
        logger.debug(
            f"Starting round execution: node_id={self._node_id} "
            f"experiment={self.experiment_id} round={self._round} "
            f"training={self.training} dataset={dataset_id} "
            f"secagg_active={secagg_active} force_secagg={force_secagg} "
            f"dp_active={dp_active} secagg_args_keys={sorted((secagg_arguments or {}).keys())}"
        )
        # Validate secagg status. Raises error if the training request is not compatible with
        # secure aggregation settings

        try:
            self._secure_aggregation = SecaggRound(
                db=self._db,
                node_id=self._node_id,
                secagg_arguments=secagg_arguments,
                secagg_active=secagg_active,
                force_secagg=force_secagg,
                experiment_id=self.experiment_id,
            )
        except FedbiomedSecureAggregationError as e:
            logger.error(repr(e))
            logger.debug(
                f"Secure aggregation configuration error details: {traceback.format_exc()}"
            )
            return self._send_round_reply(
                success=False, message="Could not configure secure aggregation on node"
            )

        # Validate and load training plan
        if tp_approval:
            approved, training_plan_ = (
                self.tp_security_manager.check_training_plan_status(
                    self.training_plan_source, TrainingPlanApprovalStatus.APPROVED
                )
            )

            if not approved:
                if training_plan_ is None:
                    logger.info("Training plan is not registered on this node.")
                    status_msg = "not registered"
                else:
                    logger.info(
                        f"Training plan '{training_plan_['name']}' is not approved by this node."
                    )
                    status_msg = "not approved"
                return self._send_round_reply(
                    False,
                    f"Training plan is {status_msg} on node id={self._node_id} name={self._node_name}",
                )
            else:
                logger.info(
                    f"Training plan has been approved by the node "
                    f"{training_plan_['name']} researcher_id={self.researcher_id}"
                )

        # Import training plan, save to file, reload, instantiate a training plan
        try:
            CurrentTPModule, CurrentTrainingPlan = utils.import_class_from_spec(
                code=self.training_plan_source, class_name=self.training_plan_class
            )
            self.training_plan = CurrentTrainingPlan()
        except Exception as e:
            error_message = "Cannot instantiate training plan object."
            logger.error(f"{error_message} Details: {repr(e)}")
            logger.debug(
                f"Training plan instantiation error details: {traceback.format_exc()}"
            )
            return self._send_round_reply(success=False, message=error_message)

        # save and load training plan to a file to be sure
        # 1. a file is associated to training plan so we can read its source, etc.
        # 2. all dependencies are applied
        training_plan_module = "model_" + str(uuid.uuid4())
        training_plan_file = os.path.join(
            self._keep_files_dir, training_plan_module + ".py"
        )
        try:
            self.training_plan.save_code(
                training_plan_file, from_code=self.training_plan_source
            )
        except Exception as e:
            error_message = "Cannot save the training plan to a local tmp dir"
            logger.error(f"Cannot save the training plan to a local tmp dir : {e}")
            logger.debug(f"Training plan save error details: {traceback.format_exc()}")
            return self._send_round_reply(success=False, message=error_message)

        del CurrentTrainingPlan
        del CurrentTPModule

        try:
            CurrentTPModule, self.training_plan = utils.import_class_object_from_file(
                training_plan_file, self.training_plan_class
            )
        except Exception as e:
            error_message = "Cannot load training plan object from file."
            logger.error(f"{error_message} Details: {repr(e)}")
            logger.debug(f"Training plan load error details: {traceback.format_exc()}")
            return self._send_round_reply(success=False, message=error_message)

        # set random state before post_init, so that the model initialization is also covered
        try:
            self._set_random_state()
        except Exception as e:
            logger.error(f"Can't set random state. Details: {repr(e)}")
            logger.debug(
                f"Random state setting error details: {traceback.format_exc()}"
            )
            # don't send error details to researcher
            return self._send_round_reply(
                success=False, message="Can't set random state."
            )

        try:
            self.training_plan.post_init(
                model_args=self.model_arguments,
                training_args=self.training_arguments,
                aggregator_args=self.aggregator_args,
                node_id=self._node_id,
                round=self._round,
            )
            logger.debug(
                f"Training plan initialized for round: experiment={self.experiment_id} "
                f"round={self._round} plan={self.training_plan.__class__.__name__} "
                f"training={self.training} dp_active={self.training_arguments.get('dp_args') is not None} "
                f"aggregator={self.aggregator_args.get('aggregator_name') if self.aggregator_args else None}",
            )
        except Exception as e:
            error_message = "Can't initialize training plan with the arguments."
            logger.error(f"{error_message} Details: {repr(e)}")
            logger.debug(
                f"Training plan initialization error details: {traceback.format_exc()}"
            )
            return self._send_round_reply(success=False, message=error_message)

        # load all initial models weights
        initial_model_weights = self.training_plan.get_model_params(
            only_trainable=False, exclude_buffers=False, local_params=None
        )

        # load node state
        previous_state_id = self._node_state_manager.previous_state_id
        if previous_state_id is not None:
            try:
                self._load_round_state(previous_state_id)
            except Exception as e:
                logger.error(f"Can't read previous node state. Details: {repr(e)}")
                logger.debug(
                    f"Previous node state load error details: {traceback.format_exc()}"
                )
                # don't send error details to researcher
                return self._send_round_reply(
                    success=False, message="Can't read previous node state."
                )

        # Reconstruct full parameters
        full_model_weights = self._reconstruct_full_params(
            initial_model_weights, self.params, self._persistent_model_weights
        )

        # Load full model parameters
        try:
            self.training_plan.set_model_params(full_model_weights, local_params=None)
        except Exception as e:
            error_message = "Cannot initialize model parameters."
            logger.error(f"{error_message} Details: {repr(e)}")
            logger.debug(
                f"Model parameters initialization error details: {traceback.format_exc()}"
            )
            return self._send_round_reply(success=False, message=error_message)
        # ---------------------------------------------------------------------

        # Process Optimizer auxiliary variables, if any.
        try:
            self.process_optim_aux_var()
        except Exception as exc:
            error_message = f"Cannot process Optimizer auxiliary variables: {repr(exc)}"
            logger.error(error_message)
            logger.debug(
                f"Optimizer auxiliary variables processing error details: {traceback.format_exc()}"
            )
            return self._send_round_reply(success=False, message=error_message)

        # Split training and validation data -------------------------------------
        try:
            self._set_training_testing_data_loaders()
        except FedbiomedError as fe:
            error_message = f"Can not create validation/train data: {repr(fe)}"
            logger.error(error_message)
            logger.debug(
                f"Validation/train data creation error details: {traceback.format_exc()}"
            )
            return self._send_round_reply(success=False, message=error_message)
        except Exception as e:
            error_message = (
                f"Undetermined error while creating data for training/validation. Can not create "
                f"validation/train data: {repr(e)}"
            )
            logger.error(error_message)
            logger.debug(
                f"Validation/train data creation error details: {traceback.format_exc()}"
            )
            return self._send_round_reply(success=False, message=error_message)
        # ------------------------------------------------------------------------

        # Validation Before Training
        if self.testing_arguments.get("test_on_global_updates", False) is not False:
            # Last control to make sure validation data loader is set.
            if self.training_plan.testing_data_loader is not None:
                try:
                    self.training_plan.testing_routine(
                        metric=self.testing_arguments.get("test_metric", None),
                        metric_args=self.testing_arguments.get("test_metric_args", {}),
                        history_monitor=self.history_monitor,
                        before_train=True,
                    )
                except FedbiomedError as e:
                    logger.error(
                        f"{ErrorNumbers.FB314.value}: During the validation phase on global parameter updates; "
                        f"{repr(e)}",
                        researcher_id=self.researcher_id,
                    )
                    logger.debug(
                        f"Validation on global parameter updates error details: {traceback.format_exc()}"
                    )
                except Exception as e:
                    logger.error(
                        f"Undetermined error during the testing phase on global parameter updates: "
                        f"{repr(e)}",
                        researcher_id=self.researcher_id,
                    )
                    logger.debug(
                        f"Validation on global parameter updates error details: {traceback.format_exc()}"
                    )
            else:
                logger.error(
                    f"{ErrorNumbers.FB314.value}: Can not execute validation routine due to missing testing dataset. "
                    f"Please make sure that `test_ratio` has been set correctly",
                    researcher_id=self.researcher_id,
                )

        # If training is activated.
        if self.training:
            logger.debug(
                "Executing training phase for round: experiment=%s round=%s dataset=%s has_testing_loader=%s has_training_loader=%s",
                self.experiment_id,
                self._round,
                dataset_id,
                getattr(self.training_plan, "testing_data_loader", None) is not None,
                getattr(self.training_plan, "training_data_loader", None) is not None,
            )
            results = {}  # type: Dict[str, Any]

            # Perform the training round.
            if self.training_plan.training_data_loader is not None:
                try:
                    rtime_before = time.perf_counter()
                    ptime_before = time.process_time()
                    self.training_plan.training_routine(
                        history_monitor=self.history_monitor, node_args=self.node_args
                    )
                    rtime_after = time.perf_counter()
                    ptime_after = time.process_time()
                except Exception as exc:
                    error_message = f"Cannot train model in round: {repr(exc)}"
                    logger.error(error_message)
                    logger.debug(f"Training error details: {traceback.format_exc()}")
                    return self._send_round_reply(success=False, message=error_message)

            # Collect Optimizer auxiliary variables, if any.

            try:
                results["optim_aux_var"] = self.collect_optim_aux_var()
            except Exception as exc:
                error_message = (
                    f"Cannot collect Optimizer auxiliary variables: {repr(exc)}"
                )
                logger.error(error_message)
                logger.debug(
                    f"Optimizer auxiliary variables collecting error details: {traceback.format_exc()}"
                )
                return self._send_round_reply(success=False, message=error_message)

            # Validation after training
            if self.testing_arguments.get("test_on_local_updates", False) is not False:
                if self.training_plan.testing_data_loader is not None:
                    try:
                        self.training_plan.testing_routine(
                            metric=self.testing_arguments.get("test_metric", None),
                            metric_args=self.testing_arguments.get(
                                "test_metric_args", {}
                            ),
                            history_monitor=self.history_monitor,
                            before_train=False,
                        )
                    except FedbiomedError as e:
                        logger.error(
                            f"{ErrorNumbers.FB314.value}: During the validation phase on local parameter updates; "
                            f"{repr(e)}",
                            researcher_id=self.researcher_id,
                        )
                        logger.debug(
                            f"Validation on local parameter updates error details: {traceback.format_exc()}"
                        )
                    except Exception as e:
                        logger.error(
                            f"Undetermined error during the validation phase on local parameter updates: "
                            f"{repr(e)}",
                            researcher_id=self.researcher_id,
                        )
                        logger.debug(
                            f"Validation on local parameter updates error details: {traceback.format_exc()}"
                        )
                else:
                    logger.error(
                        f"{ErrorNumbers.FB314.value}: Can not execute validation routine due to missing testing "
                        f"dataset please make sure that test_ratio has been set correctly",
                        researcher_id=self.researcher_id,
                    )

            # FIXME: this will fail if `self.training_plan.training_data_loader = None` (see issue )
            results["sample_size"] = len(
                self.training_plan.training_data_loader.dataset
            )
            logger.debug(
                f"Collected round outputs before reply assembly: experiment={self.experiment_id} "
                f"round={self._round} sample_size={results['sample_size']} "
                f"has_aux_var={results['optim_aux_var'] is not None} "
                f"dp_active={self.training_arguments.get('dp_args') is not None} "
                f"flatten_for_secagg={self._secure_aggregation.use_secagg}"
            )

            results["encrypted"] = False
            model_weights = self.training_plan.after_training_params(
                flatten=self._secure_aggregation.use_secagg
            )
            logger.debug(
                f"Collected training parameters for round reply: experiment={self.experiment_id} "
                f"round={self._round} parameter_count={len(model_weights)} "
                f"secagg_enabled={self._secure_aggregation.use_secagg}"
            )

            if self._secure_aggregation.use_secagg:
                logger.debug(
                    f'SecAgg active: encrypting model parameters with the secure aggregation scheme "{self._secure_aggregation.scheme.__class__.__name__}" for round {self._round}'
                )
                if results["optim_aux_var"]:
                    logger.debug(
                        "Optimizer Auxiliary variables found, they will also be encrypted."
                    )
                model_weights, enc_factor, aux_var = self._encrypt_weights_and_auxvar(
                    model_weights=model_weights,
                    optim_aux_var=results["optim_aux_var"],
                    sample_size=results["sample_size"],
                    secagg_insecure_validation=secagg_insecure_validation,
                )
                results["encrypted"] = True
                results["encryption_factor"] = enc_factor
                logger.debug(
                    f"Model parameters encrypted for round {self._round} , with encryption factor {enc_factor} and scheme {self._secure_aggregation.scheme.__class__.__name__}."
                )
                if aux_var is not None:
                    results["optim_aux_var"] = aux_var.to_dict()
            results["params"] = model_weights
            results["optimizer_args"] = self.training_plan.optimizer_args()
            results["state_id"] = self._node_state_manager.state_id

            try:
                self._save_round_state()
            except Exception as e:
                # don't send details to researcher
                logger.error(f"Error while saving round state: {repr(e)}")
                logger.debug(
                    f"Round state saving error details: {traceback.format_exc()}"
                )
                return self._send_round_reply(
                    success=False, message="Can't save new node state."
                )

            # end : clean the namespace
            del self.training_plan
            del CurrentTPModule

            return self._send_round_reply(
                success=True,
                timing={
                    "rtime_training": rtime_after - rtime_before,
                    "ptime_training": ptime_after - ptime_before,
                },
                extend_with=results,
            )
        else:
            # Only for validation
            logger.debug(
                f"Skipping training execution for round: experiment={self.experiment_id} "
                f"round={self._round} dataset={self.dataset_entry.get('dataset_id')} reason=training_disabled"
            )
            return self._send_round_reply(success=True)

    def _encrypt_weights_and_auxvar(
        self,
        model_weights: List[float],
        optim_aux_var: Dict[str, AuxVar],
        sample_size: int,
        secagg_insecure_validation: bool,
    ) -> Tuple[List[int], List[int], Optional[EncryptedAuxVar]]:
        """Encrypt model weights and (opt.) optimizer auxiliary variables.

        Args:
            model_weights: Flattened model parameters to encrypt.
            optim_aux_var: Optional optimizer auxiliary variables to encrypt.
            sample_size: Number of training samples (used to weight model
                parameters).
            secagg_insecure_validation: True if (potentially insecure) consistency check is enabled

        Returns:
            encrypted_weights: Encrypted model parameters, as a list of int.
            encryption_factor: Encryption factor (based on a secagg argument).
            encrypted_aux_var: Optional `EncryptedAuxVar` instance storing
                encrypted optimizer auxiliary variables, if any.
        """
        # Case when optimizer auxiliary variables are to be encrypted.
        # TODO; find a way to encrypt safely aux var with model weights at once. See #1250.
        if optim_aux_var:
            logger.info(
                "Encrypting model parameters and optimizer auxiliary variables."
                "This process can take some time depending on model size.",
                researcher_id=self.researcher_id,
            )
            # Flatten optimizer auxiliary variables and divide them by scaling weights.
            cryptable, enc_specs, cleartext, clear_cls = flatten_auxvar_for_secagg(
                optim_aux_var
            )
            # cryptable = [x / sample_size for x in cryptable] # ?? already done while encrypting
            # Encrypt both model parameters and optimizer aux var at once. -> NO
            encrypted_aux = self._secure_aggregation.scheme.encrypt(
                params=cryptable,
                current_round=self._round,
                weight=sample_size,
            )
            encrypted_aux = EncryptedAuxVar(
                encrypted=[encrypted_aux],
                enc_specs=enc_specs,
                cleartext=cleartext,
                clear_cls=clear_cls,
            )

        # Case when there are only model parameters to encrypt.
        else:
            logger.info(
                "Encrypting model parameters."
                "This process can take some time depending on model size.",
                researcher_id=self.researcher_id,
            )
            encrypted_aux = None

        encrypted_wgt = self._secure_aggregation.scheme.encrypt(
            params=model_weights,
            current_round=self._round,
            weight=sample_size,
        )

        encrypted_rng = None
        # At any rate, produce encryption factors.
        if (
            self._secure_aggregation.scheme.secagg_random is not None
            and secagg_insecure_validation
        ):
            encrypted_rng = self._secure_aggregation.scheme.encrypt(
                params=[self._secure_aggregation.scheme.secagg_random],
                current_round=self._round,
                weight=sample_size,
            )

        logger.info("Encryption was completed!", researcher_id=self.researcher_id)

        return encrypted_wgt, encrypted_rng, encrypted_aux

    def _send_round_reply(
        self,
        success: bool = False,
        message: str = "",
        extend_with: Optional[Dict] = None,
        timing: dict = None,
    ) -> TrainReply:
        """Sends reply to researcher after training/validation.

        Message content changes based on success status.

        Args:
            success: Declares whether training/validation is successful
            message: Message regarding the process.
            extend_with: Extends the train reply
            timing: Timing statistics
        """
        # Avoid mutable argument by default
        if extend_with is None:
            extend_with = {}
        if timing is None:
            timing = {}

        logger.debug(
            "Building round reply: experiment=%s round=%s success=%s message=%s extend_keys=%s timing_keys=%s encrypted=%s has_params=%s has_aux_var=%s",
            self.experiment_id,
            self._round,
            success,
            bool(message),
            sorted(extend_with.keys()),
            sorted(timing.keys()),
            extend_with.get("encrypted"),
            "params" in extend_with,
            extend_with.get("optim_aux_var") is not None,
        )

        # If round is not successful log error message
        reply = TrainReply(
            **{
                "node_id": self._node_id,
                "node_name": self._node_name,
                "experiment_id": self.experiment_id,
                "state_id": self._node_state_manager.state_id,
                "researcher_id": self.researcher_id,
                "success": success,
                "dataset_id": self.dataset_entry["dataset_id"] if success else "",
                "msg": message,
                "timing": timing,
                **extend_with,
            }
        )
        logger.debug(
            "Built round reply: experiment=%s round=%s reply_type=%s success=%s encrypted=%s dataset=%s",
            self.experiment_id,
            self._round,
            reply.__class__.__name__,
            reply.success,
            getattr(reply, "encrypted", None),
            getattr(reply, "dataset_id", None),
        )
        return reply

    def process_optim_aux_var(self) -> None:
        """Pass researcher-emitted Optimizer auxiliary variables, if any, to the Optimizer.

        Auxiliary variables of local parameters are reset to zero vectors.

        Raises:
            FedbiomedRoundError: if the TrainingPlan does not manage a compatible Optimizer,
                or if Secure Aggregation is active and more than one Optimizer module
                requires auxiliary variables.
            FedbiomedOptimizerError: if the Optimizer fails to ingest the auxiliary variables.
        """
        if not any(self.aux_vars):
            return
        optimizer = self._get_base_optimizer()
        if not isinstance(optimizer.optimizer, Optimizer):
            raise FedbiomedRoundError(
                "Received Optimizer auxiliary variables, but the "
                "TrainingPlan does not manage a compatible Optimizer."
            )
        if optimizer.count_nb_auxvar() > 1 and self._secure_aggregation.use_secagg:
            raise FedbiomedRoundError(
                "Can not parse more than one `declearn` module requiring auxiliary "
                "variables while Secure Aggregation activated."
            )
        full_model_weights = self.training_plan.get_model_params(
            only_trainable=False, exclude_buffers=False, local_params=None
        )
        local_params = list(
            self.training_plan.filter_model_params_by_tags(
                full_model_weights, required_tags={"local"}
            ).keys()
        )
        aux_vars = optimizer.optimizer.restore_aux(
            self.aux_vars, full_model_weights, local_params
        )
        optimizer.optimizer.set_aux(aux_vars)

    def _set_random_state(self) -> None:
        """Sets the random state of the node at the beginning of a `Round`.

        Restores the random state saved at the end of the previous `Round`, if it was
        produced with the same experiment random seed. Otherwise (first `Round` of this node,
        new experiment random seed, or no random state saved), seeds the node with a seed
        derived from the experiment random seed and the node ID. If the saved random state
        cannot be restored (e.g. missing or corrupted file), also seeds the node, with a warning.
        """
        random_state_entry = None
        previous_state_id = self._node_state_manager.previous_state_id
        if previous_state_id is not None:
            state = self._node_state_manager.get(self.experiment_id, previous_state_id)
            random_state_entry = state.get("random_state")

        restored = False
        if (
            random_state_entry is not None
            and random_state_entry["random_seed"] == self._random_seed
        ):
            try:
                random_state = Serializer.load(random_state_entry["state_path"])
                utils.set_random_state(random_state)
                restored = True
                logger.debug(f"Random state restored from state {previous_state_id}")
            except Exception as err:
                logger.warning(
                    f"Restoring random state from state {previous_state_id} failed. "
                    "Seeding again from experiment seed: results will differ from an "
                    "uninterrupted run."
                )
                logger.debug(f"Error detail {repr(err)}")

        if not restored:
            utils.seed_all(utils.derive_seed(self._random_seed, self._node_id))
            logger.debug(
                f"Random state seeded from experiment seed {self._random_seed}"
            )

    def _load_round_state(self, state_id: str) -> None:
        """Loads state of previous `Round`, given a `state_id`.

        For optimizer state:
        Loads optimizer with default values if optimizer entry has not been found
        or if Optimizer type has changed between current and previous `Round`. Should
        be called at the beginning of a `Round`, before training a model.
        If loading fails, skip the loading part and loads `Optimizer` with default values.
        For dataset splitting:
        Loads dataset splitting if any, and sets the `_dataset_splitting` attribute.
        For persistent parameters:
        Load persistent parameters saved locally during the previous `Round`

        Args:
            state_id: state_id from which to recover `Node`'s state

        Raises:
            FedbiomedRoundError: raised if `Round` doesn't have any `experiment_id` attribute.

        Returns:
            True
        """

        # define here all the object that should be reloaded from the node state database
        state = self._node_state_manager.get(self.experiment_id, state_id)

        optimizer_wrapper = self._get_base_optimizer()  # optimizer from TrainingPlan
        if (
            state["optimizer_state"] is not None
            and str(optimizer_wrapper.__class__)
            == state["optimizer_state"]["optimizer_type"]
        ):
            optim_state_path = state["optimizer_state"].get("state_path")
            try:
                optim_state = Serializer.load(optim_state_path)

                optimizer_wrapper.load_state(optim_state, load_from_state=True)
                logger.debug(f"Optimizer loaded state {optim_state}")
                logger.info(f"Optimizer from state {state_id} loaded")

            except Exception as err:
                logger.warning(
                    f"Loading Optimizer from state {state_id} failed ... Resuming Experiment with default"
                    "Optimizer state."
                )
                logger.debug(f" Error detail {repr(err)}")

        # load testing dataset if any
        if state["dataset_splitting"]:
            dataset_splitting_path = state["dataset_splitting"].get("state_path")
            try:
                split_indices = Serializer.load(dataset_splitting_path)
                self._dataset_splitting = {
                    **state["dataset_splitting"],
                    "split_indices": split_indices,
                }
                logger.debug(
                    f"Dataset splitting specification loaded from state {state['dataset_splitting']}"
                )
                logger.info(f"Dataset splitting from state id {state_id} loaded")
            except Exception as err:
                logger.warning(
                    f"Loading dataset splitting from state id {state_id} failed ... Resuming Experiment "
                    "without loading dataset splitting."
                )
                logger.debug(f" Error detail {repr(err)}")

        ## load the persistent parameters
        if state["persistent_model_weights"]:
            model_weights_path = state["persistent_model_weights"].get("state_path")
            persistent_model_weights = Serializer.load(model_weights_path)
            self._persistent_model_weights = persistent_model_weights
        else:
            self._persistent_model_weights = dict()

        # add below other components that need to be reloaded from node state database

    def _save_round_state(self) -> Dict:
        """Saves `Round` state (mainly Optimizer state, dataset splitting and persistent parameters)
        in database through [`NodeStateManager`][fedbiomed.node.node_state_manager.NodeStateManager].

        Some piece of information such as Optimizer state, dataset splitting indices and persistent
        parameters are also saved in files
        (located under <fedbiomed-node>/var/node_state<node_id>/experiment_id_<experiment_id>/).
        Should be called at the end of a `Round`, once the model has been trained.

        Entries saved in State:
        - optimizer_state:
            - optimizer_type (str)
            - state_path (str)
        - dataset_splitting:
            - state_path (str)
            - split_args (dict)
            - split_method (str)
        - persistent_model_weights:
            - state_path (str)
        - random_state:
            - random_seed (int): experiment random seed the random state derives from
            - state_path (str)

        Returns:
            `Round` state that will be saved in the database.
        """
        state: Dict[str, Any] = {}
        _success: bool = True

        # saving optimizer state
        optimizer = self._get_base_optimizer()

        optimizer_state = optimizer.save_state()
        if optimizer_state is not None:
            # this condition was made so we dont save stateless optimizers
            optim_path = self._node_state_manager.generate_folder_and_create_file_name(
                self.experiment_id,
                self._round,
                NodeStateFileName.OPTIMIZER,
            )
            Serializer.dump(optimizer_state, path=optim_path)
            logger.debug("Saving optim state")

            optimizer_state_entry: Dict = {
                "optimizer_type": str(optimizer.__class__),
                "state_path": optim_path,
            }
            # FIXME: we do not save auxiliary variables for scaffold, but not sure about what to do

        else:
            logger.warning(
                f"Unable to save optimizer state of type {type(optimizer)}. Skipping..."
            )
            _success = False
            optimizer_state_entry = None
        state["optimizer_state"] = optimizer_state_entry

        # save dataset splitting
        state["dataset_splitting"] = None
        split_args = {**self._dataset_splitting["split_args"]}
        split_method = self._dataset_splitting["split_method"]
        test_ratio = split_args.get("test_ratio", 0.0)

        # Case 1: user defined split via init_split_spec function in training plan
        if split_method == "custom":
            logger.info("Saving custom dataset splitting specification in database")
        # Case 2: random / ratio-based split
        elif split_method == "default" and 0.0 < test_ratio < 1.0:
            logger.info("Saving default dataset splitting specification in database")
        else:
            split_method = None
            logger.info(
                "No dataset splitting specification retrieved. "
                "Saving dataset splitting specification in database skipped..."
            )
        # Save splits
        if split_method is not None:
            dataset_splitting_path = (
                self._node_state_manager.generate_folder_and_create_file_name(
                    self.experiment_id, self._round, NodeStateFileName.DATASET_SPLITS
                )
            )
            Serializer.dump(
                self._dataset_splitting["split_indices"], path=dataset_splitting_path
            )
            state["dataset_splitting"] = {
                "state_path": dataset_splitting_path,
                "split_args": split_args,
                "split_method": split_method,
            }

        # save model weights with "persistent" tag
        state["persistent_model_weights"] = None
        full_model_weights = self.training_plan.get_model_params(
            only_trainable=False, exclude_buffers=False, local_params=None
        )
        # Deal with potential differential privacy, that change model parameters names
        dp_controller = self.training_plan.get_dp_controller()
        if dp_controller is not None:
            full_model_weights, _ = dp_controller.rename_params(full_model_weights)

        persistent_model_weights = self.training_plan.filter_model_params_by_tags(
            params=full_model_weights, required_tags={"persistent"}
        )
        if persistent_model_weights:
            model_weights_path = (
                self._node_state_manager.generate_folder_and_create_file_name(
                    self.experiment_id,
                    self._round,
                    NodeStateFileName.MODEL_WEIGHTS,
                )
            )
            Serializer.dump(persistent_model_weights, path=model_weights_path)
            logger.debug("Saving persistent model weights")
            model_weights_state_entry: Dict = {
                "state_path": model_weights_path,
            }
            state["persistent_model_weights"] = model_weights_state_entry

        # save random state, with the experiment random seed it derives from
        random_state_path = (
            self._node_state_manager.generate_folder_and_create_file_name(
                self.experiment_id,
                self._round,
                NodeStateFileName.RANDOM_STATE,
            )
        )
        Serializer.dump(utils.get_random_state(), path=random_state_path)
        state["random_state"] = {
            "random_seed": self._random_seed,
            "state_path": random_state_path,
        }

        # add here other object states (ie model state, ...)

        # save completed node state

        self._node_state_manager.add(self.experiment_id, state)
        if _success:
            logger.debug("Node state saved into DataBase")
        else:
            logger.debug("Node state has been partially saved into the Database")

        return state

    def collect_optim_aux_var(
        self,
    ) -> Dict[str, AuxVar]:
        """Collect auxiliary variables from the wrapped Optimizer, if any,
        and remove auxiliary variables related to local parameters, if any.

        If the TrainingPlan does not use a Fed-BioMed Optimizer, return an
        empty dict. If it does not hold any BaseOptimizer however, raise a
        FedbiomedRoundError.

        Returns:
            Auxiliary variables, as a `{module_name: module_auxvar}` dict.
        """
        optimizer = self._get_base_optimizer()
        if isinstance(optimizer.optimizer, Optimizer):
            full_aux_var = optimizer.optimizer.get_aux()
            # Remove auxiliary variables related to local parameters
            full_model_weights = self.training_plan.get_model_params(
                only_trainable=False, exclude_buffers=False, local_params=None
            )
            local_params = list(
                self.training_plan.filter_model_params_by_tags(
                    full_model_weights, required_tags={"local"}
                ).keys()
            )
            aux_var = optimizer.optimizer.filter_aux(full_aux_var, local_params)

            return aux_var
        return {}

    def _get_base_optimizer(self) -> BaseOptimizer:
        """Return the training plan's BaseOptimizer, or raise a FedbiomedRoundError.

        This method is merely a failsafe for the case when the training plan's
        optimizer initialization step is malfunctioning, which should never
        happen, lest the end-user writes wrongful code.

        Returns:
            Optimizer defined in training plan
        """
        optimizer = self.training_plan.optimizer()
        if optimizer is None:
            raise FedbiomedRoundError(
                "The TrainingPlan does not hold a BaseOptimizer after "
                "being initialized."
            )
        return optimizer

    def _set_training_testing_data_loaders(self):
        """
        Method for setting training and validation data loaders based on the training and validation
        arguments.
        """

        # Setting validation and train subsets
        training_data_loader, testing_data_loader = self._split_train_and_test_data()

        # Set models validating and training parts for training plan
        self.training_plan.set_data_loaders(
            train_data_loader=training_data_loader, test_data_loader=testing_data_loader
        )

    def _split_train_and_test_data(self) -> DataManager:
        # FIXME: incorrect type output
        """
        Method for splitting training and validation data based on training plan type.
        It calls `training_data` method of training plan.

        Raises:

            FedbiomedRoundError: - Error while calling `training_data` method
                                 - If the return value of `training_data` is not an instance of
                                   `fedbiomed.common.datamanager.DataManager`.
                                 - If `load` method of DataManager returns an error
                                 - If `load_dataset` method of DataManager returns an error
        """

        training_plan_type = (
            self.training_plan.type()
        )  # FIXME: type is not part of the BaseTrainingPlan API
        try:
            data_manager = self.training_plan.training_data()
        except Exception as e:
            raise FedbiomedRoundError(
                f"{ErrorNumbers.FB314.value}, `The method `training_data` of the "
                f"{str(training_plan_type)} has failed: {repr(e)}"
            ) from e

        # Check whether training_data returns proper instance
        # it should be always Fed-BioMed DataManager
        if not isinstance(data_manager, DataManager):
            raise FedbiomedRoundError(
                f"{ErrorNumbers.FB314.value}: The method `training_data` should return an "
                f"object instance of `fedbiomed.common.datamanager.DataManager`, "
                f"not {type(data_manager)}"
            )

        # Set loader arguments
        data_manager.extend_loader_args(self.loader_arguments)

        # Specific datamanager based on training plan
        try:
            # This data manager can be data manager for PyTorch or Sk-Learn
            data_manager.load(tp_type=training_plan_type)
        except FedbiomedError as e:
            raise FedbiomedRoundError(
                f"{ErrorNumbers.FB314.value}: Error while loading data manager; {repr(e)}"
            ) from e

        # `root` is in both `dataset_parameters` and `path`; they must be the same.
        controller_kwargs = {
            **self.dataset_entry.get("dataset_parameters", {}),
            "root": self.dataset_entry.get("path"),
        }
        if self._dlp_and_loading_block_metadata is not None:
            controller_kwargs["dlp"] = DataLoadingPlan().deserialize(
                *self._dlp_and_loading_block_metadata
            )

        data_manager.load_dataset(**controller_kwargs)

        # Set training/testing splitting parameters
        split_arguments = self._set_splitting_arguments(data_manager)

        # In case of default splitting: all Framework based data managers have the same methods
        # If testing ratio is 0,
        # self.testing_data will be equal to None
        # self.training_data will be equal to all samples
        # If testing ratio is 1,
        # self.testing_data will be equal to all samples
        # self.training_data will be equal to None

        # loading splitting indexes (if any)
        data_manager.load_state(self._dataset_splitting)

        # Split dataset as train and test

        training_loader, testing_loader = data_manager.split(
            split_arguments=split_arguments,
            test_batch_size=self.testing_arguments.get("test_batch_size"),
            is_shuffled_testing_dataset=self.is_test_data_shuffled,
        )
        # retrieve testing/training indexes
        self._dataset_splitting = data_manager.save_state()

        return training_loader, testing_loader

    def _set_splitting_arguments(self, data_manager: DataManager) -> dict[str, Any]:
        """
        Method for setting and validating splitting arguments.

        Args:
            data_manager: DataManager instance.

        Returns:
            data_manager_split_args: Dictionary containing splitting arguments
                for data manager.
        """
        # Instantiate a SplitSpec object if it exists
        split_spec = self.training_plan._get_split_spec(
            data_manager._dataset, self.split_arguments
        )

        # Get validation parameters from training arguments
        test_ratio = self.testing_arguments.get("test_ratio", 0)
        self.is_test_data_shuffled = self.testing_arguments.get(
            "shuffle_testing_dataset", False
        )
        test_global_updates = self.testing_arguments.get(
            "test_on_global_updates", False
        )
        test_local_updates = self.testing_arguments.get("test_on_local_updates", False)

        if split_spec:
            data_manager_split_args = {**self.split_arguments}
            # Instantiate the split spec in data manager
            data_manager.init_split_spec(split_spec)
            logger.warning(
                "DataManager has split spec, that will be used to split dataset for training and validation."
                "In this case, the arguments `test_ratio` and `shuffle_testing_dataset` will be ignored."
            )
            # Inform user about mismatch arguments settings
            if test_local_updates is False and test_global_updates is False:
                # If not test specification are provided, no validation will be performed
                logger.warning(
                    "DataManager has custom split specifications, but validation will not be performed "
                    "for the round, since there is no validation activated. "
                    "Please set `test_on_global_updates`, `test_on_local_updates`, or both in the "
                    "experiment.",
                    researcher_id=self.researcher_id,
                )

        else:
            data_manager_split_args = {"test_ratio": test_ratio}
            if (
                test_ratio != 0
                and test_local_updates is False
                and test_global_updates is False
            ):
                logger.warning(
                    "`test_ratio` is provided, but validation will not be performed for the round, since there is no validation activated. "
                    "Please set `test_on_global_updates`, `test_on_local_updates`, or both in the "
                    "experiment.",
                    researcher_id=self.researcher_id,
                )
            if test_ratio == 0 and (
                test_local_updates is True or test_global_updates is True
            ):
                logger.warning(
                    "Default validation is activated but no splitting arguments are provided. "
                    "Please change `test_ratio` to non-zero value to use default splitting, "
                    "or provide `init_split_spec` method in training plan for custom splitting. "
                    "Currently, no validation will be performed. Splitting dataset for validation will be ignored.",
                    researcher_id=self.researcher_id,
                )

        return data_manager_split_args

    def _reconstruct_full_params(
        self,
        initial_model_weights: Dict[str, Any],
        weights_from_researcher: Dict[str, Any],
        persistent_model_weights: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Reconstructs the full set of model parameters before training.

        This method merges parameters received from the researcher (typically
        aggregated global parameters) with locally managed parameters based on
        their associated tags ("local", "persistent").

        The reconstruction follows these rules:
            - Parameters tagged as both "local" and "persistent" are restored
            from `persistent_model_weights` if available. If not (e.g., first
            round), they are initialized from `initial_model_weights`.
            - Parameters tagged as "local" but not "persistent" are always
            reinitialized from `initial_model_weights` at each round.
            - All other parameters are kept as provided in `weights_from_researcher`.

        Args:
            initial_model_weights: initial values of all model parameters (before any training)
            weights_from_researcher: parameters received from the researcher
            persistent_model_weights: locally stored parameters saved from previous rounds

        Returns:
            the complete set of parameters to be loaded into the model before training
        """
        # Deal with the case where persistent_model_weights is None
        persistent_model_weights = (
            persistent_model_weights if persistent_model_weights is not None else {}
        )

        return {
            **initial_model_weights,
            **persistent_model_weights,
            **weights_from_researcher,
        }
