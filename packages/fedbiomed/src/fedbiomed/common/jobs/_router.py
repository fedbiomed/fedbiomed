# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

"""The router mapping a job kind to its job class."""

from typing import TYPE_CHECKING, Any, Dict, Tuple, Type

from fedbiomed.common.constants import ErrorNumbers
from fedbiomed.common.exceptions import FedbiomedTaskQueueError

from ._job import Job

if TYPE_CHECKING:
    from ._context import JobContext


class JobRouter:
    """Maps job kinds to job classes, with what each needs from its host."""

    def __init__(self) -> None:
        self._jobs: Dict[str, Tuple[Type[Job], Any]] = {}

    def add(self, job_class: Type[Job], deps: Any = None) -> None:
        """Registers `job_class` under its kind.

        Args:
            job_class: Class of the jobs of its kind.
            deps: Passed to `job_class.create` for every job; never read here.
        """
        if job_class.kind in self._jobs:
            raise FedbiomedTaskQueueError(
                f"{ErrorNumbers.FB603.value}: Job kind {job_class.kind!r} already registered"
            )
        self._jobs[job_class.kind] = (job_class, deps)

    def get(self, kind: str) -> Type[Job]:
        """Returns the job class of `kind`."""
        return self._entry(kind)[0]

    def has(self, kind: str) -> bool:
        """Tells whether a job class is registered for `kind`."""
        return kind in self._jobs

    def build(self, kind: str, ctx: "JobContext", request: Any) -> Job:
        """Returns a new job of `kind` for `request`."""
        job_class, deps = self._entry(kind)
        return job_class.create(ctx, request, deps)

    def _entry(self, kind: str) -> Tuple[Type[Job], Any]:
        try:
            return self._jobs[kind]
        except KeyError as e:
            raise FedbiomedTaskQueueError(
                f"{ErrorNumbers.FB603.value}: Unknown job kind {kind!r}"
            ) from e
