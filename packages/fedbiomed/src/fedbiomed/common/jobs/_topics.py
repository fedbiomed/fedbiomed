# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

"""Topic names of job events, shared by the node and the researcher."""


class JobTopic:
    """Topics of job events; subscribers select them by prefix."""

    STATUS = "job.status"
    PROGRESS = "job.progress"
    CANCEL_REQUESTED = "job.cancel_requested"
    PUBLIC_LOGS = "job.public_logs"
    FEEDBACK = "job.feedback"  # Decide what to use between public logs and logs
    FEEDBACK_SCALAR = "job.feedback.scalar"
    N2N_SENT = "job.n2n.sent"
    N2N_REPLIES = "job.n2n.replies"
    N2N_REQUEST_SERVED = "job.n2n.request_served"
    N2N_REQUEST_UNSERVED = "job.n2n.request_unserved"
