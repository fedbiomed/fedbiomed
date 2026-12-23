# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

from fedbiomed.common.logger import logger
from fedbiomed.common.message import SearchRequest
from fedbiomed.researcher.requests import DiscardOnTimeout

from ._job import Job


class SearchJob(Job):
    """Find datasets carrying all requested tags."""

    def __init__(self, tags: list[str], **kwargs) -> None:
        """Initialize the request.

        Args:
            tags: Tags to match. An empty list matches all datasets.
            **kwargs: Arguments forwarded to Job.
        """
        super().__init__(**kwargs)
        self._tags = tags

    def execute(self) -> dict[str, list[dict]]:
        """Return matching datasets indexed by node ID, skipping empty results."""
        message = SearchRequest(researcher_id=self._researcher_id, tags=self._tags)
        data_found = {}
        with self._reqs.send(
            message, self._node_filter, policies=[DiscardOnTimeout(5)]
        ) as request:
            for node_id, reply in request.replies().items():
                if reply.databases:
                    data_found[node_id] = reply.databases
                    logger.info(
                        f"Node selected for training -> {reply.node_name}\n"
                        f"Node ID is -> {reply.node_id}"
                    )

            for node_id, error in request.errors().items():
                logger.warning(
                    f"Node with name {error.node_name} has returned an error.\n"
                    f"Details can be seen below:\n"
                    f"Node {node_id} has returned error from search request {error.extra_msg}"
                )

        if not data_found:
            logger.info(f"No available dataset found in nodes with tags: {self._tags}")

        return data_found
