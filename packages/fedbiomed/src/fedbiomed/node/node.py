# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

"""
Core code of the node component.
"""

import enum
import os
from contextlib import AbstractContextManager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Callable, Dict, List, Optional, Union

from fedbiomed import __version__
from fedbiomed.common.certificate_manager import (
    CERTIFICATE_EXPIRY_WARNING_DAYS,
    CertificateManager,
    certificate_expiry,
    certificate_san_names,
    expiring_certificates,
    is_loopback_name,
)
from fedbiomed.common.constants import JOBS_FOLDER_NAME, ComponentType, ErrorNumbers
from fedbiomed.common.exceptions import FedbiomedCertificateError, FedbiomedError
from fedbiomed.common.jobs import (
    EventBus,
    JobManager,
    JobOutcome,
    JobStatus,
    JobStore,
    JobTopic,
)
from fedbiomed.common.logger import logger
from fedbiomed.common.message import ErrorMessage, Message, OverlayMessage
from fedbiomed.common.synchro import EventWaitExchange
from fedbiomed.common.utils import read_file
from fedbiomed.node.config import NodeConfig
from fedbiomed.node.dataset_manager import DatasetManager
from fedbiomed.node.jobs import FeedbackForwarder, NodeJobDeps, build_router
from fedbiomed.node.requests import NodeToNodeRouter
from fedbiomed.node.training_plan_security_manager import TrainingPlanSecurityManager
from fedbiomed.transport.client import (
    ClientStatus,
    NodeClientIdentity,
    ResearcherCredentials,
)
from fedbiomed.transport.controller import GrpcController


class DiagnosticSeverity(enum.Enum):
    """How much a certificate finding matters to a node that is starting."""

    PROBLEM = "problem"
    WARNING = "warning"


@dataclass(frozen=True)
class CertificateDiagnostic:
    """One finding about the certificates a node holds."""

    severity: DiagnosticSeverity
    message: str

    def to_dict(self) -> Dict[str, str]:
        """The finding as plain values, for surfaces that serialize it."""
        return {"severity": self.severity.value, "message": self.message}


def certificate_diagnostics(config: NodeConfig) -> List[CertificateDiagnostic]:
    """What is wrong with the certificates a node holds, before it starts.

    Reports as a problem what stops the node from connecting, and as a warning
    what it tolerates but an operator should fix. `Node` raises on the problems as
    it builds its credentials, so what any surface reports here is what the node
    itself goes on to enforce.

    A message states the remedy without naming a command or a screen, so the CLI
    and the GUI show the same text and neither sends the reader to the other.

    Without mutual authentication the node presents no identity and pins nothing,
    so nothing here stops it starting; what is registered is still reported, to be
    fixed before mutual authentication is turned on.
    """
    mutual_authentication = config.getbool(
        "authentication", "mutual_authentication", fallback="False"
    )
    blocking = (
        DiagnosticSeverity.PROBLEM
        if mutual_authentication
        else DiagnosticSeverity.WARNING
    )

    registered = CertificateManager(
        db_path=config.getpath("default", "db"),
        component_type=config.COMPONENT_TYPE,
    ).list()
    expiring = expiring_certificates(registered, CERTIFICATE_EXPIRY_WARNING_DAYS)

    diagnostics = []
    researcher_host = config.get("researcher", "ip")

    # A node registers at most one certificate -- its researcher's -- so what is
    # registered says on its own whether the node can pin one.
    if len(registered) > 1:
        diagnostics.append(
            CertificateDiagnostic(
                blocking,
                f"{len(registered)} certificates are registered, but a node registers "
                "at most one -- its researcher's -- so the certificate to pin is "
                "ambiguous. Delete all but the certificate of the researcher this "
                "node connects to.",
            )
        )
    elif not registered and mutual_authentication:
        diagnostics.append(
            CertificateDiagnostic(
                DiagnosticSeverity.PROBLEM,
                "Mutual authentication is enabled but no researcher certificate is "
                "registered, so the node has none to pin. Register the researcher "
                "certificate.",
            )
        )

    for document in registered:
        component_id = document["component_id"]
        san_names = certificate_san_names(document["certificate"])

        # The node verifies the researcher under a name read from its certificate,
        # and refuses a certificate that states none.
        if not san_names:
            diagnostics.append(
                CertificateDiagnostic(
                    blocking,
                    f"The certificate registered for {component_id} states no host, so "
                    "the node cannot verify the researcher under the address it dials. "
                    "Request the researcher to reissue it for the hosts nodes reach it "
                    "at.",
                )
            )
        # Two loopback forms are the same machine, which the channel resolves for
        # itself, so they are not a mismatch.
        elif researcher_host not in san_names and not (
            is_loopback_name(researcher_host)
            and any(is_loopback_name(name) for name in san_names)
        ):
            diagnostics.append(
                CertificateDiagnostic(
                    DiagnosticSeverity.WARNING,
                    f"The certificate registered for {component_id} is issued for "
                    f"{', '.join(san_names)}, which does not include the configured "
                    f"researcher host {researcher_host}. The channel is verified under "
                    f"{san_names[0]}, the first name the certificate carries.",
                )
            )

    # An expired certificate is refused at the handshake, so it stops the node
    # rather than merely warning it.
    now = datetime.now(timezone.utc)
    for component_id, expiry in expiring:
        if expiry <= now:
            diagnostics.append(
                CertificateDiagnostic(
                    blocking,
                    f"The certificate registered for {component_id} expired on "
                    f"{expiry:%Y-%m-%d}, so the researcher's identity is refused at "
                    "the handshake. Request the researcher to renew it, and register "
                    "the new certificate here.",
                )
            )
        else:
            diagnostics.append(
                CertificateDiagnostic(
                    DiagnosticSeverity.WARNING,
                    f"The certificate registered for {component_id} expires on "
                    f"{expiry:%Y-%m-%d}. Request the researcher to renew it, and "
                    "register the new certificate here.",
                )
            )

    # The node reads both to build the identity it presents, so either one missing
    # stops it.
    if mutual_authentication:
        for label, key in (
            ("private key", "private_key"),
            ("certificate", "public_key"),
        ):
            path = config.getpath("certificate", key)
            if not os.path.isfile(path):
                diagnostics.append(
                    CertificateDiagnostic(
                        DiagnosticSeverity.PROBLEM,
                        f"The node {label} is missing from {path}, so the node cannot "
                        "present its identity under mutual authentication.",
                    )
                )

        # The researcher verifies the certificate the node presents, so the node's
        # own expiry stops it just as the researcher's does.
        certificate_path = config.getpath("certificate", "public_key")
        if os.path.isfile(certificate_path):
            try:
                expiry = certificate_expiry(read_file(certificate_path))
            except FedbiomedError as exp:
                diagnostics.append(
                    CertificateDiagnostic(
                        DiagnosticSeverity.PROBLEM,
                        f"This node's certificate at {certificate_path} could not be "
                        f"read: {exp}",
                    )
                )
            else:
                if expiry is None:
                    diagnostics.append(
                        CertificateDiagnostic(
                            DiagnosticSeverity.PROBLEM,
                            f"This node's certificate at {certificate_path} is not "
                            "readable PEM, so the node cannot present its identity "
                            "under mutual authentication. Issue a new one and send "
                            "it to the researcher to register.",
                        )
                    )
                elif expiry <= now:
                    diagnostics.append(
                        CertificateDiagnostic(
                            DiagnosticSeverity.PROBLEM,
                            f"This node's certificate expired on {expiry:%Y-%m-%d}, so "
                            "the researcher refuses the connection. Issue a new one "
                            "and send it to the researcher to register.",
                        )
                    )
                elif expiry <= now + timedelta(days=CERTIFICATE_EXPIRY_WARNING_DAYS):
                    diagnostics.append(
                        CertificateDiagnostic(
                            DiagnosticSeverity.WARNING,
                            f"This node's certificate expires on {expiry:%Y-%m-%d}. "
                            "Issue a new one and send it to the researcher to "
                            "register.",
                        )
                    )

    return diagnostics


class NodeContext:
    """What a node command acts on: the node's local state.

    Holds what the node keeps on disk -- its configuration, datasets and
    training plans -- and nothing else: what the user typed belongs to
    `NodeCLI`, running a node to `node_pm`.

    Acting on this state needs neither a running node nor the means to run
    one, so commands get this rather than a `Node`. A running node holds one
    of these too, as the local state it operates on.

    The managers are public so callers can swap them, notably for testing.
    """

    dataset_manager: DatasetManager
    tp_security_manager: TrainingPlanSecurityManager

    def __init__(self, config: NodeConfig) -> None:
        """Constructor of the class.

        Args:
            config: Configuration of the node the commands act on.
        """
        self._config = config
        self.dataset_manager = DatasetManager(
            self.config.getpath("default", "db"),
            min_samples=self.config.getint("security", "minimum_samples"),
        )
        self.tp_security_manager = TrainingPlanSecurityManager(
            db=self.config.getpath("default", "db"),
            node_id=self.config.get("default", "id"),
            node_name=self.config.get("default", "name"),
            tp_approval=self.config.getbool("security", "training_plan_approval"),
        )

    @property
    def config(self) -> NodeConfig:
        """Configuration of the node the commands act on."""
        return self._config


class Node:
    """Core code of the node component.

    Defines the behaviour of the node, while communicating
    with the researcher through the `Messaging`: each request of the researcher
    is run as a job of the job engine, in the `long` or the `immediate` lane.

    Owns a `NodeContext`: the local state it operates on.
    """

    def __init__(
        self,
        config: NodeConfig,
        node_args: Union[dict, None] = None,
        on_connection_state: Optional[Callable] = None,
    ):
        """Constructor of the class.

        Attributes:
            config: Node configuration
            node_args: Command line arguments for node.
            on_connection_state: Called with the state of the researcher connection
                whenever it changes. None records nothing.
        """
        self.node_args = node_args or {}
        self._on_connection_state = on_connection_state
        self._debug = bool(self.node_args.get("debug", False)) or os.environ.get(
            "FBM_DEBUG", ""
        ).lower() in ("1", "true", "yes")

        self._context = NodeContext(config)
        self._node_id = self.config.get("default", "id")
        self._node_name = self.config.get("default", "name")

        try:
            researcher = self._researcher_credentials()
        except FedbiomedCertificateError as exp:
            # The node stops here, so the reason is recorded where the connection
            # state is read from, and not only in the logs.
            if self._on_connection_state:
                self._on_connection_state(
                    state=ClientStatus.FAILED,
                    host=self.config.get("researcher", "ip"),
                    port=self.config.get("researcher", "port"),
                    mtls=True,
                    identity_verified=False,
                    operation="mtls_startup_refused",
                    reason=str(exp),
                )
            raise

        self._grpc_client = GrpcController(
            node_id=self._node_id,
            researchers=[researcher],
            on_message=self.on_message,
            on_connection_state=on_connection_state,
        )

        self._pending_requests = EventWaitExchange(remove_delivered=True)
        self._controller_data = EventWaitExchange(remove_delivered=False)
        self._n2n_router = NodeToNodeRouter(
            self._node_id,
            self.config.getpath("default", "db"),
            self._grpc_client,
            self._pending_requests,
            self._controller_data,
        )

        # Initialize security audit logging
        logger.set_security_logs(root_path=self.config.root)

        logger.configure_security(
            component_id=self._node_id,
            component_name=ComponentType.NODE,
            fedbiomed_version=__version__,
        )

        # Log node creation
        logger.security_event(
            operation="node_initialized",
            status="success",
            researcher_id=None,
            node_name=self._node_name,
            config_path=self.config.root,
        )

        self._init_jobs()

    def _init_jobs(self) -> None:
        """Builds the job engine, then ends the jobs a previous run left active.

        Recovery runs here, before messaging starts, so it never ends a job received
        by this run.
        """
        store = JobStore(
            self.config.getpath("default", "db"),
            os.path.join(self.config.root, JOBS_FOLDER_NAME),
        )
        self._events = EventBus(store)
        self._events.subscribe(
            FeedbackForwarder(self._grpc_client.send), topic=JobTopic.LOG
        )
        deps = NodeJobDeps(
            context=self._context,
            node_id=self._node_id,
            node_name=self._node_name,
            node_args=self.node_args,
            n2n_router=self._n2n_router,
            grpc_client=self._grpc_client,
            pending_requests=self._pending_requests,
            controller_data=self._controller_data,
        )
        self._jobs = JobManager(
            store,
            build_router(deps),
            events=self._events,
            slots={"long": 1, "immediate": 1},
            wrap=self._job_context,
            on_done=self._on_job_done,
        )

        # Recover jobs left active by a previous run,
        # before messaging starts, so this
        for job in self._jobs.recover():
            logger.security_event(
                operation="job_interrupted",
                status=job["status"],
                researcher_id=job.get("owner_id"),
                job_id=job["job_id"],
                message_type=job["kind"],
                experiment_id=job.get("experiment_id"),
                request_id=job.get("request_id"),
            )
        store.purge(older_than_days=30)

    def _researcher_credentials(self) -> ResearcherCredentials:
        """Builds the researcher connection credentials.

        When mutual authentication is enabled through the `[authentication]` config
        section, the node attaches its own client identity and pins the registered
        researcher certificate. Otherwise it trusts whichever certificate the endpoint
        presents on connect.

        Returns:
            Credentials used to connect to the researcher gRPC server.

        Raises:
            FedbiomedCertificateError: mutual authentication is enabled but the
                certificates the node needs are missing or unusable.
        """
        credentials = ResearcherCredentials(
            port=self.config.get("researcher", "port"),
            host=self.config.get("researcher", "ip"),
        )

        if not self.config.getbool(
            "authentication", "mutual_authentication", fallback="False"
        ):
            return credentials

        problems = [
            diagnostic.message
            for diagnostic in certificate_diagnostics(self.config)
            if diagnostic.severity is DiagnosticSeverity.PROBLEM
        ]
        if problems:
            raise FedbiomedCertificateError(
                f"{ErrorNumbers.FB619.value}: The node cannot connect under mutual "
                "authentication: " + " ".join(problems)
            )

        credentials.mtls = True
        credentials.node_identity = self._node_identity()
        credentials.certificate = self._pinned_researcher_certificate()
        return credentials

    def _node_identity(self) -> NodeClientIdentity:
        """Loads the node's own client identity used for mutual authentication.

        Returns:
            The node's client identity (private key and certificate chain)
            presented to the researcher under mutual authentication.

        Raises:
            FedbiomedCertificateError: the node's certificate or private key
                could not be read.
        """
        try:
            private_key = read_file(self.config.getpath("certificate", "private_key"))
            certificate_chain = read_file(
                self.config.getpath("certificate", "public_key")
            )
        except FedbiomedError as exp:
            raise FedbiomedCertificateError(
                f"{ErrorNumbers.FB619.value}: Mutual authentication is enabled but "
                f"this node's certificate or private key could not be read: {exp}"
            ) from exp

        return NodeClientIdentity(
            private_key=private_key.encode("utf-8"),
            certificate_chain=certificate_chain.encode("utf-8"),
        )

    def _pinned_researcher_certificate(self) -> bytes:
        """Resolves the registered researcher server certificate to pin.

        The node connects to the single researcher declared in its `[researcher]`
        config section, and registers that researcher's certificate and no other,
        so the certificate to pin is the single registered one. That there is
        exactly one is established by `certificate_diagnostics`, which the caller
        runs first.

        Returns:
            The researcher's public server certificate, pinned under mutual
            authentication.
        """
        certificates = CertificateManager(
            db_path=self.config.getpath("default", "db"),
            component_type=self.config.COMPONENT_TYPE,
        ).list()

        return certificates[0]["certificate"].encode("utf-8")

    @property
    def node_id(self):
        """Returns id of the node"""
        return self._node_id

    @property
    def node_name(self):
        """Returns id of the node"""
        return self._node_name

    @property
    def config(self):
        """Return node config"""
        return self._context.config

    @property
    def dataset_manager(self) -> DatasetManager:
        """Manager of the node's datasets, held by its context."""
        return self._context.dataset_manager

    @dataset_manager.setter
    def dataset_manager(self, manager: DatasetManager) -> None:
        self._context.dataset_manager = manager

    @property
    def tp_security_manager(self) -> TrainingPlanSecurityManager:
        """Manager of the node's training plans, held by its context."""
        return self._context.tp_security_manager

    @tp_security_manager.setter
    def tp_security_manager(self, manager: TrainingPlanSecurityManager) -> None:
        self._context.tp_security_manager = manager

    def add_task(self, task: Message) -> None:
        """Submits a request as a job, in the lane of its job class.

        Args:
            task: Request of the researcher.
        """
        self._jobs.submit(
            task.__name__,
            task.to_dict(),
            request_id=getattr(task, "request_id", None),
            owner_id=getattr(task, "researcher_id", None),
            experiment_id=getattr(task, "experiment_id", None),
        )
        # Log task added to queue
        logger.security_event(
            operation="task_queued",
            status="queued",
            researcher_id=getattr(task, "researcher_id", None),
            message_type=task.__name__,
            experiment_id=getattr(task, "experiment_id", None),
            request_id=getattr(task, "request_id", None),
        )

    def on_message(self, msg: dict):
        """Handler to be used with `Messaging` class (ie the messager).

        Called when a  message arrives through the `Messaging`. Overlay messages go
        to the node-to-node router; every request with a job class is submitted as a
        job, replied to when the job ends; anything else is answered with an error.

        Args:
            msg: Incoming message from Researcher.
        """
        message: Message
        try:
            message = Message.from_dict(msg)
        except FedbiomedError as e:
            logger.error(e)  # Message was not properly formatted
            resid = msg.get("researcher_id", "unknown_researcher_id")
            self.send_error(
                ErrorNumbers.FB301,
                extra_msg="Message was not properly formatted",
                researcher_id=resid,
                request_id=msg.get("request_id"),
            )
        else:
            logger.debug(
                "Received researcher message type=%s req=%s researcher=%s experiment=%s dataset=%s round=%s",
                message.__name__,
                getattr(message, "request_id", None),
                getattr(message, "researcher_id", None),
                getattr(message, "experiment_id", None),
                getattr(message, "dataset_id", None),
                getattr(message, "round", None),
            )

            # Set security context for all logs related to this message
            with logger.security_context(
                researcher_id=getattr(message, "researcher_id", None),
                message_type=message.__name__,
                request_id=getattr(message, "request_id", None),
                experiment_id=getattr(message, "experiment_id", None),
            ):
                # Log incoming message
                logger.security_event(
                    operation="message_received_from_researcher",
                    status="received",
                )

                match message.__name__:
                    case OverlayMessage.__name__:
                        self._n2n_router.submit(message)
                    case kind if self._jobs.accepts(kind):
                        logger.debug(
                            "Queueing node task type=%s req=%s experiment=%s",
                            kind,
                            getattr(message, "request_id", None),
                            getattr(message, "experiment_id", None),
                        )
                        self._submit(message)
                    case _:
                        resid = msg.get("researcher_id", "unknown_researcher_id")
                        self.send_error(
                            ErrorNumbers.FB301,
                            extra_msg="This request handler is not implemented "
                            f"{message.__class__.__name__} is not implemented",
                            researcher_id=resid,
                            request_id=getattr(message, "request_id", None),
                        )

    def _submit(self, message: Message) -> None:
        """Submits a request as a job; answers an error if it cannot be queued."""
        try:
            self.add_task(message)
        except Exception as e:
            # Top level of a researcher request: the node must not crash on it,
            # and the researcher gets no internal detail
            logger.error(f"Cannot queue {message.__name__}: {e}")
            self.send_error(
                ErrorNumbers.FB300,
                extra_msg=f"{ErrorNumbers.FB300.value}: Request could not be queued",
                researcher_id=getattr(message, "researcher_id", "<unknown>"),
                request_id=getattr(message, "request_id", None),
            )

    def _job_context(self, job: dict) -> AbstractContextManager:
        """Security log context of a job."""
        return logger.security_context(
            researcher_id=job.get("owner_id"),
            message_type=job.get("kind"),
            request_id=job.get("request_id"),
            experiment_id=job.get("experiment_id"),
        )

    def _on_job_done(self, job: dict, outcome: JobOutcome) -> None:
        """Replies to the request a job ran.

        Args:
            job: Row of the job.
            outcome: How the job ended.
        """
        researcher_id = job.get("owner_id") or "<unknown>"
        request_id = job.get("request_id")
        reply = outcome.result
        with self._job_context(job):
            if outcome.status == JobStatus.CANCELLED:
                self.send_error(
                    ErrorNumbers.FB328,
                    extra_msg=f"{ErrorNumbers.FB328.value}: {outcome.error}",
                    researcher_id=researcher_id,
                    request_id=request_id,
                )
            elif isinstance(reply, ErrorMessage):
                self.send_error(
                    ErrorNumbers.__members__.get(reply.errnum, ErrorNumbers.FB300),
                    extra_msg=reply.extra_msg,
                    researcher_id=researcher_id,
                    request_id=request_id,
                )
            elif isinstance(reply, Message):
                self._grpc_client.send(reply)
                logger.security_event(operation=f"{reply.__name__}_sent", status="sent")
            else:
                self.send_error(
                    ErrorNumbers.FB300,
                    extra_msg="Round error: " + (outcome.error or ""),
                    researcher_id=researcher_id,
                    request_id=request_id,
                )

    def task_manager(self) -> None:
        """Runs the jobs of the node until `stop_jobs` is called."""
        self._jobs.serve()

    def stop_jobs(self, reason: str) -> None:
        """Stops the jobs: running ones end `INTERRUPTED`, queued ones stay queued.

        Args:
            reason: Why the jobs stop, recorded on the interrupted jobs.
        """
        self._jobs.shutdown(reason)
        self._events.close()

    def start_protocol(self) -> None:
        """Start the node to node router thread, for handling node to node message"""
        self._n2n_router.start()

    def start_messaging(self, on_finish: Optional[Callable] = None):
        """Calls the start method of messaging class.

        Args:
            on_finish: Called when the tasks for handling all known researchers have finished.
                Callable has no argument.
        """
        # Log node start
        logger.security_event(
            operation="node_started",
            status="success",
            researcher_id=None,
            node_name=self._node_name,
        )
        self._grpc_client.start(on_finish)

    def is_connected(self) -> bool:
        """Checks if node is ready for communication with researcher

        Returns:
            True if node is ready, False if node is not ready
        """
        return self._grpc_client.is_connected()

    def send_error(
        self,
        errnum: ErrorNumbers = ErrorNumbers.FB300,
        extra_msg: str = "",
        researcher_id: str = "<unknown>",
        broadcast: bool = False,
        request_id: str = None,
    ):
        """Sends an error message.

        Args:
            errnum: Code of the error.
            extra_msg: Additional human readable error message.
            researcher_id: Destination researcher.
            broadcast: Broadcast the message all available researchers
                regardless of specific researcher.
            request_id: Optional request i to reply as error to a request.
        """
        researcher_host = self.config.get("researcher", "ip")
        researcher_port = self.config.get("researcher", "port")
        try:
            connected = self.is_connected()
        except Exception:
            connected = False

        try:
            logger.debug(
                "Preparing error reply errnum=%s req=%s researcher=%s broadcast=%s connected=%s destination=%s:%s msg_len=%d",
                errnum.name,
                request_id,
                researcher_id,
                broadcast,
                connected,
                researcher_host,
                researcher_port,
                len(extra_msg),
                stack_info=True,
            )

            # Log error to console and security audit log in one call
            logger.error(
                extra_msg,
                extra={
                    "is_security": True,
                    "operation": "error_sent",
                    "status": "error",
                    "request_id": request_id,
                    "error_code": errnum.name,
                    "error_message": extra_msg,
                    "broadcast": broadcast,
                },
                researcher_id=researcher_id if researcher_id != "<unknown>" else None,
                broadcast=broadcast,
            )

            self._grpc_client.send(
                ErrorMessage(
                    request_id=request_id,
                    errnum=errnum.name,
                    node_id=self._node_id,
                    node_name=self._node_name,
                    extra_msg=extra_msg,
                    researcher_id=researcher_id,
                ),
                broadcast=broadcast,
            )

            logger.debug(
                "Error reply dispatched errnum=%s req=%s researcher=%s broadcast=%s connected=%s",
                errnum.name,
                request_id,
                researcher_id,
                broadcast,
                connected,
            )
        except Exception as e:
            logger.error(
                f"{ErrorNumbers.FB601.value}: Cannot send error message: {e}",
                exc_info=True,
            )
