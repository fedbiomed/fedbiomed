# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

"""Job types and the router mapping a job kind to its job type."""

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, ClassVar, Dict, Optional

from fedbiomed.common.constants import ErrorNumbers
from fedbiomed.common.exceptions import FedbiomedTaskQueueError

if TYPE_CHECKING:
    from fedbiomed.common.jobs._context import JobContext


class JobType(ABC):
    """Runs one kind of job. Registered on a `JobRouter` under `kind`."""

    kind: ClassVar[str]
    queue: ClassVar[str] = "default"

    def decode(self, payload: Any) -> Any:
        """Returns the request of a stored payload."""
        return payload

    def describe(self, request: Any) -> Optional[dict]:
        """Returns a small summary of the request for listings."""
        return None

    @abstractmethod
    def run(self, ctx: "JobContext", request: Any) -> Any:
        """Does the work and returns the result."""

    def error_of(self, result: Any) -> Optional[str]:
        """Returns the error of a result that counts as a failure, else None."""
        return None

    def encode_result(self, result: Any) -> Any:
        """Returns what is stored of the result."""
        return result


class JobRouter:
    """Maps job kinds to job types."""

    def __init__(self) -> None:
        self._types: Dict[str, JobType] = {}

    def add(self, job_type: JobType) -> None:
        """Registers `job_type` under its kind."""
        if job_type.kind in self._types:
            raise FedbiomedTaskQueueError(
                f"{ErrorNumbers.FB603.value}: Job kind {job_type.kind!r} already registered"
            )
        self._types[job_type.kind] = job_type

    def get(self, kind: str) -> JobType:
        """Returns the job type of `kind`."""
        try:
            return self._types[kind]
        except KeyError as e:
            raise FedbiomedTaskQueueError(
                f"{ErrorNumbers.FB603.value}: Unknown job kind {kind!r}"
            ) from e

    def has(self, kind: str) -> bool:
        """Tells whether a job type is registered for `kind`."""
        return kind in self._types
