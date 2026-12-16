"""Fake `BaseTrainingPlan` subclass nullifying most methods, for tests use."""

import time
from typing import Any, Dict, Optional
from unittest import mock

import torch
from fedbiomed.common.constants import TrainingPlans
from fedbiomed.common.datamanager import DataManager
from fedbiomed.common.dataset import Dataset
from fedbiomed.common.models import Model
from fedbiomed.common.optimizers import BaseOptimizer
from fedbiomed.common.training_plans import (
    BaseTrainingPlan,
    FedSGDRegressor,
    TorchTrainingPlan,
)


# Fakes TrainingPlan (either `fedbiomed.common.torchnn`` or `fedbiomed.common.fedbiosklearn`)
class FakeModel(BaseTrainingPlan):
    """Fake `BaseTrainingPlan` subclass nullifying most methods.

    This class is designed to be used in the context of tests.
    Important notes:
      - Its wrapped `Model` is an auto-spec mock object.
      - The latter deterministically returns a list of int when queried
        for its model parameters, that have values [1, 2, 3, 4].
      - The `training_routine` method implements a 1-second sleep action.
    """

    SLEEPING_TIME = 1  # time that simulate training (in seconds)

    def __init__(self, model_args: Optional[Dict[str, Any]] = None, **kwargs):
        super().__init__()
        # For testing Job model_args
        self.model_args = model_args
        self._optimizer_args = {}
        self._model = mock.create_autospec(Model, instance=True)
        self._model.get_weights.return_value = {"coefs": [1, 2, 3, 4]}
        self._optimizer = mock.create_autospec(BaseOptimizer, instance=True)
        self._optimizer.save_state = mock.MagicMock(return_value=None)
        self._optimizer.optimizer = mock.MagicMock()

    def post_init(
        self,
        model_args: Dict[str, Any],
        training_args: Dict[str, Any],
        aggregator_args: Optional[Dict[str, Any]] = None,
        node_id: Optional[str] = None,
        round: Optional[int] = None,
    ) -> None:
        """Fake 'post_init', that does not make use of input arguments."""
        super().post_init(
            model_args, training_args, aggregator_args, node_id=node_id, round=round
        )

    def model(self):
        return self._model

    def load(self, path: str, to_params: bool):
        """Fakes `load` method of TrainingPlan classes,
        used for loading model parameters. API mimickes
        TrainingPlan 's `load` method, but passed arguments
        are unused

        Args:
            path (str): originally, the path where the parameters model
            are stored. Unused in this dummy class.
            to_params (bool): originally, whether to return parameter into
            the model or into a dictionary. Unused in this dummy class.
        """

    def init_optimizer(self, optimizer_args: Dict[str, Any]):
        """Fakes `init_optimizer` method, used to initialize an optimizer (either framework
        specific like pytorch optimizer, or non-framework specific like declearn)

        Args:
            optimizer_args: optimizer parameters as a dictionary
        """

    def optimizer(self):
        return self._optimizer

    def init_dependencies(self):
        return [
            "from fedbiomed.common.training_plans import BaseTrainingPlan",
            "from typing import Any, Dict, Optional",
            "from unittest import mock",
            "import time",
            "from fedbiomed.common.constants import TrainingPlans",
            "import torch",
            "from torch.utils.data import Dataset, DataLoader",
            "from fedbiomed.common.models import Model",
            "from fedbiomed.common.optimizers import BaseOptimizer",
            "from fedbiomed.common.datamanager import DataManager",
        ]

    def save(self, filename: str, results: Dict[str, Any] = None):
        """
        Fakes `save` method of TrainingPlan classes, originally used for
        saving node's local model. Passed argument are unused.

        Args:
            filename (str): originally, the name of the file
            that will contain the saved parameters. Unused in this
            dummy class.
            results (Dict[str, Any]): originally, contains the
            results of the training. Unused in this method.
        """

    def save_code(self, path: str, from_code: Optional[str] = None):
        """
        Fakes `save_code` method of TrainingPlan classes, originally used for
        saving codes of model class. Passed argument are unused.

        Args:
            path (str): saving path
        """
        super().save_code(path, from_code=from_code)

    def training_routine(self, **kwargs):
        """Fakes `training_routine` method of TrainingPlan classes. Originally
        used for training the model. Passed arguments are unused.
        Sleeps for a certain amount of time (set by SLEEPING_TIME attribute),
        so it mimics a training and able timing tests.
        """
        time.sleep(FakeModel.SLEEPING_TIME)

    def testing_routine(self, metric, metric_args, history_monitor, before_train: bool):
        pass


class FakeSamples(Dataset):
    """Five samples, loaded from nowhere."""

    def load(self, root, to_format, **kwargs):
        pass

    def __len__(self):
        return 5

    def __getitem__(self, idx):
        return torch.tensor([float(idx)]), torch.tensor(1.0)


class FakeDataPlan(FakeModel):
    """`FakeModel` training on `FakeSamples` with the PyTorch data manager."""

    def type(self):
        return TrainingPlans.TorchTrainingPlan

    def training_data(self):
        return DataManager(dataset=FakeSamples())


class FakeTorchTrainingPlan(FakeModel, TorchTrainingPlan):
    _model = mock.create_autospec(Model, instance=True)

    def init_model(self):
        pass

    def training_data(self):
        pass

    def training_step(self):
        pass


class FakeSKLearnTrainingPlan(FedSGDRegressor):
    def training_data(self, batch_size):
        pass


class FakeTorchTrainingPlan2(TorchTrainingPlan):
    def init_dependencies(self):
        return [
            "from fedbiomed.common.training_plans import BaseTrainingPlan",
            "from typing import Any, Dict, Optional",
            "from unittest import mock",
            "import time",
            "from fedbiomed.common.constants import TrainingPlans",
            "import torch",
            "from torch.utils.data import Dataset, DataLoader",
            "from fedbiomed.common.models import Model",
            "from fedbiomed.common.optimizers import BaseOptimizer",
            "from fedbiomed.common.datamanager import DataManager",
        ]

    def init_optimizer(self):
        pass

    def init_model(self):
        pass

    def training_data(self):
        pass

    def training_step(self):
        pass
