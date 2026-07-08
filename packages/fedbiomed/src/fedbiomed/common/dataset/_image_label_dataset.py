# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from typing import Callable, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T
from PIL import Image

from fedbiomed.common.constants import ErrorNumbers
from fedbiomed.common.dataset_controller import (
    ImageFolderController,
    MedNistController,
    MnistController,
)
from fedbiomed.common.dataset_types import (
    DataReturnFormat,
    DatasetDataItem,
    ImageSpec,
)
from fedbiomed.common.exceptions import FedbiomedError, FedbiomedValueError

from ._dataset import Dataset


class _ImageLabelDataset(Dataset):
    "Dataset where data and target are implicitly predefined by the controller"

    _native_to_framework = {
        DataReturnFormat.SKLEARN: np.array,
        DataReturnFormat.TORCH: lambda x: (
            T.ToTensor()(x)  # In case the target is a PIL Image
            if isinstance(x, (Image.Image, np.ndarray))
            else torch.tensor(x)
        ),
    }

    def __init__(
        self,
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
    ):
        if type(self) is _ImageLabelDataset:
            raise FedbiomedValueError(
                f"{ErrorNumbers.FB632.value}: "
                "`_ImageLabelDataset` cannot be instantiated directly"
            )
        self._transform = self._validate_transform(transform)
        self._target_transform = self._validate_transform(target_transform)

    def load(
        self,
        root: Union[str, Path],
        to_format: DataReturnFormat,
    ) -> None:
        """Finalize initialization of object to be able to recover items

        Args:
            root: path to the dataset root
            to_format: format associated to expected return format
        """
        self.to_format = to_format
        self._init_controller(root=root)
        self._validate_initial_sample()

    def _validate_initial_sample(self) -> None:
        """Validate format conversion and transforms on the first sample."""
        sample = self._controller.get_sample(0)
        self._validate_format_and_transformations(
            sample["data"],
            self._transform,
            label="data",
        )
        self._validate_format_and_transformations(
            sample["target"],
            self._target_transform,
            label="target",
        )

    def __getitem__(self, idx: int) -> Tuple[DatasetDataItem, DatasetDataItem]:
        if self._controller is None:
            raise FedbiomedError(
                f"{ErrorNumbers.FB632.value}: Dataset object has not completed "
                "initialization. It is not ready to use yet."
            )

        sample = self._controller.get_sample(idx)
        sample = self.apply_transforms(sample)
        return sample["data"], sample["target"]

    def analytics_schema(self):
        """Return schema associated with federated analytics."""
        return ImageSpec(), None

    def get_attributes(self, columns: Optional[list[str]] = None) -> pd.DataFrame:
        """Returns per-sample attributes indexed like __getitem__.

        These attributes can be used for dataset splitting for example.
        For ImageLabelDataset, the only attribute available is the "target" label.

        Args:
            columns: list of column names to return. If None, returns all available
                attributes. For ImageLabelDataset, the only valid column is "target".

        Raises:
            FedbiomedError: if the dataset has not completed initialization, or
                if requested columns are not available in the dataset attributes.
        """

        if self._controller is None:
            raise FedbiomedError(
                f"{ErrorNumbers.FB632.value}: Dataset object has not completed "
                "initialization. It is not ready to use yet."
            )
        df = pd.DataFrame(
            {"target": [self._controller.get_target(idx) for idx in range(len(self))]},
            index=pd.RangeIndex(len(self)),
        )

        if columns is not None:
            missing_cols = set(columns) - set(df.columns)
            if missing_cols:
                raise FedbiomedError(
                    f"{ErrorNumbers.FB632.value}: Requested columns {missing_cols} "
                    "are not available in the dataset attributes."
                )
            df = df[columns]
        return df


class ImageFolderDataset(_ImageLabelDataset):
    _controller_cls = ImageFolderController


class MedNistDataset(_ImageLabelDataset):
    _controller_cls = MedNistController


class MnistDataset(_ImageLabelDataset):
    _controller_cls = MnistController

    def load(
        self,
        root: Union[str, Path],
        to_format: DataReturnFormat,
        train: bool = True,
        download: bool = False,
    ) -> None:
        """Finalize initialization of object to be able to recover items

        Args:
            root: path to the dataset root
            to_format: format associated to expected return format
            train: if true then train files are used
            download: if true then downloads and extracts the files if they do not
                exist. Off by default: a deployed dataset is already under `root`.
        """
        self.to_format = to_format
        self._init_controller(root=root, train=train, download=download)
        self._validate_initial_sample()
