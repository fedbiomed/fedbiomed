"""Training plans the functional tests send to the node.

Each class is sent as source code, extracted with `inspect.getsource`: it must be
self-contained, with every import it needs listed in `init_dependencies`.
"""

import torch
import torch.nn as nn
from fedbiomed.common.datamanager import DataManager
from fedbiomed.common.dataset import TabularDataset
from fedbiomed.common.training_plans import TorchTrainingPlan

from . import gate  # noqa: F401 - imported by GatedTP on the node


class TinyRegressionTP(TorchTrainingPlan):
    """Linear regression of `y` on `x1, x2` (see `data.write_regression_csv`)."""

    def init_dependencies(self):
        return ["from fedbiomed.common.dataset import TabularDataset"]

    def init_model(self, model_args):
        return nn.Linear(2, 1)

    def training_step(self, data, target):
        output = self.model().forward(data).float()
        return torch.nn.MSELoss()(output, target)

    def training_data(self):
        dataset = TabularDataset(
            input_columns=["x1", "x2"],
            target_columns=["y"],
            transform=lambda xs: torch.as_tensor(xs, dtype=torch.float32),
            target_transform=lambda xs: torch.as_tensor(xs, dtype=torch.float32),
        )
        return DataManager(dataset=dataset, shuffle=False)


class FailingTP(TorchTrainingPlan):
    """Fails in its first training step."""

    def init_dependencies(self):
        return ["from fedbiomed.common.dataset import TabularDataset"]

    def init_model(self, model_args):
        return nn.Linear(2, 1)

    def training_step(self, data, target):
        raise RuntimeError("training step failure requested by the test")

    def training_data(self):
        dataset = TabularDataset(
            input_columns=["x1", "x2"],
            target_columns=["y"],
            transform=lambda xs: torch.as_tensor(xs, dtype=torch.float32),
            target_transform=lambda xs: torch.as_tensor(xs, dtype=torch.float32),
        )
        return DataManager(dataset=dataset, shuffle=False)


class ExitingTP(TorchTrainingPlan):
    """Exits in its first training step."""

    def init_dependencies(self):
        return ["from fedbiomed.common.dataset import TabularDataset"]

    def init_model(self, model_args):
        return nn.Linear(2, 1)

    def training_step(self, data, target):
        raise SystemExit("exit requested by the test")

    def training_data(self):
        dataset = TabularDataset(
            input_columns=["x1", "x2"],
            target_columns=["y"],
            transform=lambda xs: torch.as_tensor(xs, dtype=torch.float32),
            target_transform=lambda xs: torch.as_tensor(xs, dtype=torch.float32),
        )
        return DataManager(dataset=dataset, shuffle=False)


class GatedTP(TorchTrainingPlan):
    """Waits in each training step for the gate named in `model_args["gate"]`."""

    def init_dependencies(self):
        return [
            "from fedbiomed.common.dataset import TabularDataset",
            "from functional.node.harness import gate",
        ]

    def init_model(self, model_args):
        return nn.Linear(2, 1)

    def training_step(self, data, target):
        gate.wait(self.model_args()["gate"])
        output = self.model().forward(data).float()
        return torch.nn.MSELoss()(output, target)

    def training_data(self):
        dataset = TabularDataset(
            input_columns=["x1", "x2"],
            target_columns=["y"],
            transform=lambda xs: torch.as_tensor(xs, dtype=torch.float32),
            target_transform=lambda xs: torch.as_tensor(xs, dtype=torch.float32),
        )
        return DataManager(dataset=dataset, shuffle=False)
