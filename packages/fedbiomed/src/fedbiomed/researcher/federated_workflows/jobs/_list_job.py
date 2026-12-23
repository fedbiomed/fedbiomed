# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

import tabulate

from fedbiomed.common.logger import logger
from fedbiomed.common.message import ListRequest
from fedbiomed.researcher.requests import DiscardOnTimeout

from ._job import Job


class ListJob(Job):
    """List datasets on responding nodes, optionally displaying them as tables."""

    def __init__(self, verbose: bool = False, **kwargs) -> None:
        """Initialize the request.

        Args:
            verbose: Log a table for each node with datasets.
            **kwargs: Arguments forwarded to Job.
        """
        super().__init__(**kwargs)
        self._verbose = verbose

    def execute(self) -> dict[str, list[dict]]:
        """Return datasets indexed by node ID, including empty lists."""
        message = ListRequest(researcher_id=self._researcher_id)
        with self._reqs.send(
            message, self._node_filter, policies=[DiscardOnTimeout(5)]
        ) as request:
            data_found = {
                node_id: reply.databases for node_id, reply in request.replies().items()
            }

        if self._verbose:
            for node_id, datasets in data_found.items():
                info = f"\n Node: {node_id} | Number of Datasets: {len(datasets)}"
                if datasets:
                    rows = [row.values() for row in datasets]
                    table = tabulate.tabulate(rows, datasets[0].keys(), tablefmt="grid")
                    logger.info(f"{info} \n{table}\n")
                else:
                    logger.info(f"{info} No data has been set up for this node.")

        return data_found
