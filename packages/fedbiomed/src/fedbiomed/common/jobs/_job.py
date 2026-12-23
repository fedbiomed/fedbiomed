# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

"""The job: one execution of a request."""

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, ClassVar, Optional

if TYPE_CHECKING:
    from ._context import JobContext


class Job(ABC):
    """One execution of a request: built by `create` for one job, then run once.

    Registered on a `JobRouter` under `kind`; `queue` names its lane. A job object
    lives for one execution only, so it can keep its state on `self`.
    """

    kind: ClassVar[str]
    queue: ClassVar[str] = "default"

    def __init__(self, ctx: "JobContext", request: Any, deps: Any = None) -> None:
        """Initialize.

        Args:
            ctx: Context of the job.
            request: Decoded request of the job.
            deps: What the job needs from its host, as registered on the router.
        """
        self._ctx = ctx
        self._request = request
        self._deps = deps

    @classmethod
    def decode(cls, payload: Any) -> Any:
        """Returns the request of a stored payload."""
        return payload

    @classmethod
    def describe(cls, request: Any) -> Optional[dict]:
        """Returns a small summary of the request for listings."""
        return None

    @classmethod
    def create(cls, ctx: "JobContext", request: Any, deps: Any) -> "Job":
        """Builds the job of `request`; override it when the constructor differs."""
        return cls(ctx, request, deps)

    @abstractmethod
    def run(self) -> Any:
        """Does the work and returns the result."""

    def error_of(self, result: Any) -> Optional[str]:
        """Returns the error of a result that counts as a failure, else None."""
        return None

    def encode_result(self, result: Any) -> Any:
        """Returns what is stored of the result."""
        return result
