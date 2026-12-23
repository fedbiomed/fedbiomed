# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

"""Router of the node jobs."""

from fedbiomed.common.jobs import JobRouter

from ._base_job import NodeJobDeps
from ._fa_job import FAJob
from ._preproc_job import PreprocJob
from ._request_jobs import (
    ApprovalJob,
    ListJob,
    PingJob,
    SearchJob,
    TrainingPlanStatusJob,
)
from ._secagg_jobs import AdditiveSSSetupJob, SecaggDeleteJob, SecaggSetupJob
from ._train_job import TrainJob

JOBS = (
    TrainJob,
    SecaggSetupJob,
    AdditiveSSSetupJob,
    FAJob,
    PreprocJob,
    PingJob,
    SearchJob,
    ListJob,
    ApprovalJob,
    TrainingPlanStatusJob,
    SecaggDeleteJob,
)


def build_router(deps: NodeJobDeps) -> JobRouter:
    """Router of every node job, each built over `deps`."""
    router = JobRouter()
    for job_class in JOBS:
        router.add(job_class, deps)
    return router
