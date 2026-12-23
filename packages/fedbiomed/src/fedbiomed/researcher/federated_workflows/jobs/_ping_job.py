# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

from fedbiomed.common.message import PingRequest
from fedbiomed.researcher.requests import DiscardOnTimeout

from ._job import Job


class PingJob(Job):
    """Check which nodes respond to a ping."""

    def execute(self) -> list[str]:
        """Return the IDs of responding nodes."""
        message = PingRequest(researcher_id=self._researcher_id)
        with self._reqs.send(
            message, self._node_filter, policies=[DiscardOnTimeout(5)]
        ) as request:
            return list(request.replies())
