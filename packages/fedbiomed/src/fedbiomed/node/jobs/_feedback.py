# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

"""Forwards the log events of node jobs to the researcher."""

from typing import Callable

from fedbiomed.common.jobs import JobTopic
from fedbiomed.common.message import FeedbackMessage, Log, Message, Scalar


class FeedbackForwarder:
    """Event bus subscriber: sends `job.log` events as `FeedbackMessage`s.

    `job.log.scalar` becomes a scalar feedback, `job.log` a log feedback, both for
    the researcher that owns the job. Other topics are ignored.
    """

    def __init__(self, send: Callable[[Message], None]) -> None:
        """Initialize.

        Args:
            send: Sends a message to the researcher.
        """
        self._send = send

    def __call__(self, event: dict) -> None:
        """Sends the feedback of `event`, if it carries one."""
        data = event.get("data") or {}
        match event["topic"]:
            case JobTopic.LOG_SCALAR:
                feedback = FeedbackMessage(
                    researcher_id=event["owner_id"], scalar=Scalar(**data)
                )
            case JobTopic.LOG:
                feedback = FeedbackMessage(
                    researcher_id=event["owner_id"], log=Log(**data)
                )
            case _:
                return
        self._send(feedback)
