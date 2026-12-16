# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

import ipaddress
import os
import shutil
import threading
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple, Union

from cryptography import x509
from cryptography.exceptions import UnsupportedAlgorithm
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID
from sqlalchemy import select
from tabulate import tabulate

from fedbiomed.common.config import Config
from fedbiomed.common.constants import (
    CERTS_FOLDER_NAME,
    ComponentType,
    ErrorNumbers,
)
from fedbiomed.common.db import get_database
from fedbiomed.common.db_entries import CertificateEntry
from fedbiomed.common.exceptions import FedbiomedCertificateError, FedbiomedError
from fedbiomed.common.logger import logger
from fedbiomed.common.utils import read_file

# Subject organization marking a certificate as issued by Fed-BioMed.
CERT_ORGANIZATION = "Fed-BioMed"
# TLS role a generated certificate's Extended Key Usage declares it for.
CERT_PURPOSE_SERVER = "server"
CERT_PURPOSE_CLIENT = "client"
# TLS role each component acts in: a node dials the researcher, which serves.
_COMPONENT_PURPOSE = {
    ComponentType.NODE.name: CERT_PURPOSE_CLIENT,
    ComponentType.RESEARCHER.name: CERT_PURPOSE_SERVER,
}
CERTIFICATE_EXPIRY_WARNING_DAYS = 30
# A private key is the component's identity: only the component reads it.
_PRIVATE_KEY_FILE_MODE = 0o600


def _validated_component_type(component_type: str) -> str:
    """Returns the component type, which is `NODE` or `RESEARCHER` and nothing else.

    Both what a component's certificate declares and the rules its registrations
    are held to follow from this value, so anything else is refused rather than
    falling through to the researcher's, which are the permissive ones.

    Raises:
        FedbiomedCertificateError: the value is not one of the two component types.
    """
    if component_type not in ComponentType.__members__:
        raise FedbiomedCertificateError(
            f"{ErrorNumbers.FB619.value}: `{component_type}` is not a component "
            f"type. It is one of {', '.join(ComponentType.__members__)}."
        )
    return component_type


def certificate_subject_field(
    certificate: bytes, oid: x509.ObjectIdentifier
) -> Optional[str]:
    """Extracts a subject field (e.g. `CN=` or `O=`) from a PEM certificate.

    Args:
        certificate: PEM encoded certificate.
        oid: Subject attribute OID, e.g. `x509.oid.NameOID.COMMON_NAME`.

    Returns:
        The field value, or None if absent or unparsable.
    """
    try:
        return (
            x509.load_pem_x509_certificate(certificate)
            .subject.get_attributes_for_oid(oid)[0]
            .value
        )
    except (IndexError, AttributeError, TypeError, ValueError):
        return None


def certificate_component_id(certificate: Union[bytes, str]) -> Optional[str]:
    """Component id of a PEM certificate, or None if Fed-BioMed did not issue it.

    The CommonName counts as a component id only on a certificate whose organization is
    Fed-BioMed; any other issuer puts what it likes there. Self-asserted, so it says how
    to read the field, not that the certificate is trusted.
    """
    if isinstance(certificate, str):
        certificate = certificate.encode("utf-8")

    organization = certificate_subject_field(certificate, NameOID.ORGANIZATION_NAME)
    if organization != CERT_ORGANIZATION:
        return None

    return certificate_subject_field(certificate, NameOID.COMMON_NAME)


def is_loopback_name(name: str) -> bool:
    """Whether a host name or address is one of the forms of the local machine."""
    try:
        address = ipaddress.ip_address(name)
    except ValueError:
        return name.lower() == "localhost"

    # `is_loopback` follows the mapping itself only from CPython 3.11.10 on.
    mapped = getattr(address, "ipv4_mapped", None)
    return (address if mapped is None else mapped).is_loopback


def san_entry(name: str) -> x509.GeneralName:
    """The SAN entry a host name or address belongs in.

    TLS never matches an address against a `dNSName` entry, so an IP literal is
    issued as an `iPAddress` and everything else as a name.
    """
    try:
        return x509.IPAddress(ipaddress.ip_address(name))
    except ValueError:
        return x509.DNSName(name)


def certificate_san_names(certificate: Union[bytes, str]) -> List[str]:
    """Hosts and addresses a certificate is valid for.

    Read from the Subject Alternative Name, the only place a certificate states
    them: the Common Name is free text and carries no host.

    Only `dNSName` and `iPAddress` entries, the two TLS matches a server name
    against; an e-mail address, a URI or a blank entry names no server.

    Args:
        certificate: PEM encoded certificate.

    Returns:
        The host names and addresses the certificate is valid for, empty when it
        declares none or cannot be read.
    """
    if isinstance(certificate, str):
        certificate = certificate.encode("utf-8")

    try:
        extensions = x509.load_pem_x509_certificate(certificate).extensions
        return [
            str(entry.value)
            for entry in extensions.get_extension_for_class(
                x509.SubjectAlternativeName
            ).value
            if isinstance(entry, (x509.DNSName, x509.IPAddress))
            # Kept as written, since that is the name TLS matches
            and str(entry.value).strip()
        ]
    except (x509.ExtensionNotFound, TypeError, ValueError, AttributeError):
        return []


def certificate_audit_fields(certificate: Union[bytes, str]) -> Dict[str, str]:
    """Identifying fields of a peer certificate, for security audit events.

    Reports the certificate a peer authenticated with precisely enough to trace
    it back to an issued credential, without emitting the certificate itself.
    Called while logging a connection, so a certificate that cannot be described
    yields an empty dict instead of raising into the connection path.
    """
    if isinstance(certificate, str):
        certificate = certificate.encode("utf-8")
    try:
        cert = x509.load_pem_x509_certificate(certificate)
        fields = {
            "cert_subject": cert.subject.rfc4514_string(),
            "cert_issuer": cert.issuer.rfc4514_string(),
            # Hex, as serials exceed what JSON consumers hold exactly as integers.
            "cert_serial": f"{cert.serial_number:x}",
            "cert_not_after": f"{cert.not_valid_after_utc:%Y-%m-%dT%H:%M:%SZ}",
        }
    except (TypeError, ValueError, AttributeError):
        return {}

    try:
        extension = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName)
        san_names = [str(entry.value) for entry in extension.value]
    except (x509.ExtensionNotFound, TypeError, ValueError, AttributeError):
        san_names = []
    if san_names:
        fields["cert_san"] = ",".join(san_names)

    return fields


def certificate_expiry(certificate: Union[bytes, str]) -> Optional[datetime]:
    """Expiry date (`notAfter`, UTC) of a PEM certificate, or None if unparsable."""
    if isinstance(certificate, str):
        certificate = certificate.encode("utf-8")
    try:
        return x509.load_pem_x509_certificate(certificate).not_valid_after_utc
    except (TypeError, ValueError):
        return None


def expiring_certificates(
    certificates: List[dict], within_days: int
) -> List[Tuple[str, datetime]]:
    """`(component_id, expiry)` of the certificates, as `CertificateManager.list`
    returns them, expiring within `within_days` (or expired), soonest first."""
    threshold = datetime.now(timezone.utc) + timedelta(days=within_days)
    expiring = []
    for doc in certificates:
        expiry = certificate_expiry(doc["certificate"])
        if expiry is not None and expiry <= threshold:
            expiring.append((doc["component_id"], expiry))
    return sorted(expiring, key=lambda item: item[1])


def certificate_fingerprint(certificate: Union[bytes, str]) -> Optional[bytes]:
    """SHA-256 fingerprint of a PEM certificate, or None if unparsable.

    Identifies a certificate by what it contains rather than by its PEM text,
    which TLS layers re-encode: the certificate a peer presents is compared to
    the registered one on this value.
    """
    if isinstance(certificate, str):
        certificate = certificate.encode("utf-8")
    try:
        return x509.load_pem_x509_certificate(certificate).fingerprint(hashes.SHA256())
    except (TypeError, ValueError):
        return None


def back_up_file(path: str) -> Optional[str]:
    """Copies a file aside under a fixed `.bak` name, returning where it went.

    One backup is kept, of the file that was replaced last: a new one overwrites
    it, so a component never accumulates the keys it has retired. A copy rather
    than a move: the file stays readable at its own path until it is overwritten,
    so a failure midway leaves the component with the file it was already serving.

    Returns:
        Path of the backup, or None when there was no file to back up.
    """
    if not os.path.isfile(path):
        return None

    backup = f"{path}.bak"
    shutil.copy2(path, backup)

    return backup


def _public_key_bytes(key) -> bytes:
    """A public key in the one encoding, so that two of them compare by value."""
    return key.public_bytes(
        encoding=serialization.Encoding.DER,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )


def validate_certificate_pair(
    certificate: str, private_key: str, component_id: Optional[str] = None
) -> None:
    """Checks a certificate and private key can serve as a component's identity.

    What a component would otherwise discover at startup or mid-handshake is
    checked here instead, while the pair it currently serves is still in place.

    Raises:
        FedbiomedCertificateError: either part is unreadable, the key does not
            belong to the certificate, the certificate is outside its validity
            window, or Fed-BioMed issued it for a component other than
            `component_id`.
    """
    try:
        parsed = x509.load_pem_x509_certificate(certificate.encode("utf-8"))
    except (TypeError, ValueError) as exp:
        raise FedbiomedCertificateError(
            f"{ErrorNumbers.FB619.value}: The certificate is not readable PEM: {exp}"
        ) from exp

    try:
        parsed_key = serialization.load_pem_private_key(
            private_key.encode("utf-8"), password=None
        )
    except (TypeError, ValueError, UnsupportedAlgorithm) as exp:
        # The underlying error is an OpenSSL dump that tells the user nothing.
        raise FedbiomedCertificateError(
            f"{ErrorNumbers.FB619.value}: The private key could not be read. It has "
            "to be an unencrypted private key in PEM format."
        ) from exp

    if _public_key_bytes(parsed_key.public_key()) != _public_key_bytes(
        parsed.public_key()
    ):
        raise FedbiomedCertificateError(
            f"{ErrorNumbers.FB619.value}: The private key does not match the "
            "certificate, so this pair could never complete a handshake."
        )

    now = datetime.now(timezone.utc)
    if parsed.not_valid_after_utc < now:
        raise FedbiomedCertificateError(
            f"{ErrorNumbers.FB619.value}: The certificate expired on "
            f"{parsed.not_valid_after_utc:%Y-%m-%d}, so every connection made with it "
            "would fail."
        )

    if parsed.not_valid_before_utc > now:
        raise FedbiomedCertificateError(
            f"{ErrorNumbers.FB619.value}: The certificate is not valid before "
            f"{parsed.not_valid_before_utc:%Y-%m-%d %H:%M} UTC, so every connection "
            "made with it would fail until then."
        )

    certificate_id = certificate_component_id(certificate)
    if component_id is not None and certificate_id not in (None, component_id):
        raise FedbiomedCertificateError(
            f"{ErrorNumbers.FB619.value}: The certificate was issued by Fed-BioMed "
            f"for `{certificate_id}`, not for this component, `{component_id}`. "
            "Install a pair issued for this component."
        )


def write_certificate_pair(
    config: Config, certificate: str, private_key: str
) -> Dict[str, Optional[str]]:
    """Writes a pair to the paths a component's configuration points at.

    Every surface writes here rather than anywhere of its own, so the component
    keeps reading the files its configuration already names. The pair that was in
    place is kept as the single backup, replacing the one kept before it. The
    certificate is written re-encoded as PEM.

    Returns:
        Where each displaced file was backed up, by role, with None for a role
        that had no file in place.
    """
    # `cryptography` reads a PEM whose line breaks were lost, e.g. pasted on one
    # line, which the OpenSSL gRPC loads it with does not: written re-encoded.
    certificate = (
        x509.load_pem_x509_certificate(certificate.encode("utf-8"))
        .public_bytes(serialization.Encoding.PEM)
        .decode("utf-8")
    )

    certificate_path = config.getpath("certificate", "public_key")
    private_key_path = config.getpath("certificate", "private_key")

    backups = {
        "certificate": back_up_file(certificate_path),
        "private_key": back_up_file(private_key_path),
    }
    # A retired key is still key material, and `back_up_file` copies the mode the
    # file had: one issued before the mode was restricted would stay readable.
    if backups["private_key"]:
        os.chmod(backups["private_key"], _PRIVATE_KEY_FILE_MODE)

    for path in (certificate_path, private_key_path):
        os.makedirs(os.path.dirname(path), exist_ok=True)

    with open(certificate_path, "w") as file:
        file.write(certificate)

    # The key may have arrived over HTTP; it is not left readable to anyone but
    # the component. Opened restricted, so it is never briefly readable either.
    descriptor = os.open(
        private_key_path,
        os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
        _PRIVATE_KEY_FILE_MODE,
    )
    with open(descriptor, "w") as file:
        file.write(private_key)
    # `os.open` applies the mode only to a file it creates.
    os.chmod(private_key_path, _PRIVATE_KEY_FILE_MODE)

    return backups


class TrustedCertificateBundle:
    """Registered certificates, for mutual authentication.

    Answers the two questions the researcher asks of its registry: which
    certificates to trust (the PEM bundle, as the trusted-certificate source of
    the gRPC server) and, for a certificate a peer presented, which component it is
    registered as. Each call re-reads the certificate database, so certificates
    registered or deleted after startup take effect without a restart. Thread-safe:
    called from gRPC handshake threads.

    Certificates expiring within `CERTIFICATE_EXPIRY_WARNING_DAYS` are reported
    once each, on the first read after they enter that window.
    """

    def __init__(self, db_path: str):
        """
        Args:
            db_path: Path of the researcher's database file, as in its config.
        """
        self._db_path = db_path
        self._certificate_manager = CertificateManager(
            db_path=db_path, component_type=ComponentType.RESEARCHER.name
        )
        self._lock = threading.Lock()
        self._bundle: bytes = b""
        self._component_ids: Dict[bytes, str] = {}
        self._warned: set = set()

    def __call__(self) -> bytes:
        """Current PEM bundle, read from the database."""
        with self._lock:
            self._refresh()
            return self._bundle

    def component_id(self, certificate: Union[bytes, str]) -> Optional[str]:
        """Component id the given certificate is registered under.

        The authoritative identity of a peer: every registered certificate has a
        component id, taken from its own `CN=` field or supplied at registration, so
        this also identifies certificates embedding no Fed-BioMed identity.

        Args:
            certificate: PEM encoded certificate, as presented by the peer.

        Returns:
            The registered component id, or None if the certificate is unparsable,
            not registered, or registered under more than one component id.
        """
        fingerprint = certificate_fingerprint(certificate)
        if fingerprint is None:
            return None

        with self._lock:
            self._refresh()
            return self._component_ids.get(fingerprint)

    def _refresh(self) -> None:
        """Re-reads the database. The caller holds the lock.

        When the database cannot be read, e.g. locked by another process past the
        timeout, what was last read is kept and the read retried on the next call.
        """
        try:
            documents = self._certificate_manager.list()
            expiring = expiring_certificates(documents, CERTIFICATE_EXPIRY_WARNING_DAYS)

            registrations: Dict[bytes, List[str]] = {}
            for doc in documents:
                fingerprint = certificate_fingerprint(doc["certificate"])
                if fingerprint is not None:
                    registrations.setdefault(fingerprint, []).append(
                        doc["component_id"]
                    )

            component_ids = {}
            for fingerprint, registered in registrations.items():
                registered_ids = sorted(set(registered))
                # A certificate under several component ids identifies none of them:
                # binding a peer to an arbitrary one of them would let each act
                # under the others' identity. Left unmapped, so peers presenting
                # it are refused until the registry is corrected.
                if len(registered_ids) > 1:
                    msg = (
                        "The same certificate is registered "
                        f"under {', '.join(f'`{p}`' for p in registered_ids)} in "
                        f"{self._db_path}; "
                        "none of them can be authenticated with it. Delete the "
                        "duplicate registrations."
                    )
                    logger.warning(msg)
                    logger.security_event(
                        operation="certificate_ambiguous_identity",
                        status="warning",
                        db_path=self._db_path,
                        component_ids=registered_ids,
                        detail=msg,
                    )
                    continue
                component_ids[fingerprint] = registered_ids[0]

            self._bundle = "\n".join(d["certificate"] for d in documents).encode(
                "utf-8"
            )
            self._component_ids = component_ids
            self._warn_expiring(expiring)
        except FedbiomedError as e:
            msg = (
                f"Could not read certificate database {self._db_path}: {e}. "
                "Keeping the certificates from the last successful read, if any."
            )
            logger.warning(msg)
            logger.security_event(
                operation="certificate_store_unreadable",
                status="warning",
                db_path=self._db_path,
                detail=msg,
            )

    def _warn_expiring(self, expiring: List[Tuple[str, datetime]]) -> None:
        """Reports certificates expiring soon, once per certificate.

        A renewed certificate has a new expiry date, so it is reported again while
        it remains within the warning window.

        Args:
            expiring: `(component_id, expiry)` of certificates expiring soon.
        """
        for component_id, expiry in expiring:
            if (component_id, expiry) not in self._warned:
                msg = (
                    f"Certificate `{component_id}` expires on "
                    f"{expiry:%Y-%m-%d}; register an updated certificate to avoid "
                    "connection failures."
                )
                logger.warning(msg)
                logger.security_event(
                    operation="certificate_expiring",
                    status="warning",
                    component_id=component_id,
                    expires_on=f"{expiry:%Y-%m-%d}",
                    detail=msg,
                )
        self._warned = set(expiring)


class CertificateManager:
    """Certificate manager to manage certificates of parties

    A manager is one component's, and the rules a registration has to satisfy are
    that component's. Its type is therefore held here rather than passed at each
    call, so that no caller registers under another component's rules.

    Each public method runs in one transaction of the component's database.
    """

    # Tables this manager owns; the only ones it reads or writes
    MODELS = (CertificateEntry,)

    def __init__(self, db_path: str, component_type: str):
        """Opens a component's database, creating the missing `MODELS` tables.

        Args:
            db_path: Path of the component's database file, as in its config.
            component_type: Type of the component the manager belongs to, `NODE`
                or `RESEARCHER`.

        Raises:
            FedbiomedCertificateError: the component type is neither `NODE` nor
                `RESEARCHER`.
        """
        self._component_type: str = _validated_component_type(component_type)
        self._database = get_database(db_path)
        self._database.create_tables(self.MODELS)

    def get(self, component_id: str) -> Optional[dict]:
        """Returns the certificate registered for `component_id`, or None."""
        with self._database.transaction() as session:
            entry = session.get(CertificateEntry, component_id)
            certificate = entry.to_dict() if entry is not None else None

        return certificate

    def delete(self, component_id: str) -> None:
        """Deletes the certificate registered for `component_id`, if any."""
        with self._database.transaction() as session:
            entry = session.get(CertificateEntry, component_id)
            if entry is None:
                return
            # Kept to describe the revoked certificate once the deletion is committed
            certificate = entry.certificate
            session.delete(entry)

        logger.security_event(
            operation="certificate_deleted",
            status="success",
            component_id=component_id,
            **certificate_audit_fields(certificate),
        )

    def list(self, verbose: bool = False) -> List[dict]:
        """Lists registered certificates.

        Args:
            verbose: Prints list of registered certificates in tabular format

        Returns:
            List of certificate objects registered in DB
        """
        with self._database.transaction() as session:
            certificates = [
                entry.to_dict() for entry in session.scalars(select(CertificateEntry))
            ]

        if verbose:
            to_print = []
            for doc in certificates:
                expiry = certificate_expiry(doc["certificate"])
                to_print.append(
                    {
                        "component_id": doc["component_id"],
                        "expires": expiry.strftime("%Y-%m-%d") if expiry else "unknown",
                    }
                )

            print(tabulate(to_print, headers="keys"))

        return certificates

    def register_certificate(
        self,
        certificate_path: str,
        component_id: Optional[str] = None,
        upsert: bool = False,
    ) -> str:
        """Registers the certificate stored at the given path.

        Reads the file; `register` holds the rules, the meaning of every other
        argument and the returned component id.

        Raises:
            FedbiomedCertificateError: the path is not a file, or `register` rejects
                the certificate.
        """
        if not os.path.isfile(certificate_path):
            raise FedbiomedCertificateError(
                f"{ErrorNumbers.FB619.value}: Certificate path does not represents a file."
            )

        return self.register(
            certificate=read_file(certificate_path),
            component_id=component_id,
            upsert=upsert,
        )

    def register(
        self,
        certificate: str,
        component_id: Optional[str] = None,
        upsert: bool = False,
    ) -> str:
        """Registers a certificate, applying every rule a stored certificate must meet.

        The single entry point for granting trust: it validates, then writes. Callers
        holding a file use `register_certificate` instead, and no caller writes to the
        table directly. Which rules apply follows from the component this manager was
        opened for: a node holds one certificate, its researcher's, and requires it to
        state a host. The certificate is stored re-encoded as PEM.

        The component id may be recovered from the certificate's `CN=`, but only on a
        certificate Fed-BioMed issued (`O=Fed-BioMed`); any other issuer's `CN=` is
        free text:

        - certificate carries an identity, `component_id` omitted: recovered;
        - certificate carries none: `component_id` is required;
        - both present: they must be the same.

        Args:
            certificate: PEM encoded certificate to register.
            component_id: ID of the component the certificate belongs to. Optional
                when the certificate embeds an identity in `CN=`, required otherwise.
            upsert: Replaces the certificate registered for that component; without
                it, registering a component twice raises.

        Returns:
            The component id the certificate was registered under, which the caller
            may not have supplied: it is recovered from the certificate when
            `component_id` is omitted.

        Raises:
            FedbiomedCertificateError: If the certificate cannot be read or has
                expired; if `component_id` is neither given nor recoverable from the
                certificate; if a given `component_id` conflicts with the certificate
                identity; if the certificate is already registered under another
                component id; or, on a node, if it already holds a certificate for
                another component or is given one stating no host.
        """
        # Every rule below passes on a certificate it cannot read, so reject it first.
        try:
            # `cryptography` reads a PEM whose line breaks were lost, e.g. pasted on
            # one line, which the OpenSSL gRPC hands it to does not: stored re-encoded.
            certificate = (
                x509.load_pem_x509_certificate(certificate.encode("utf-8"))
                .public_bytes(serialization.Encoding.PEM)
                .decode("utf-8")
            )
        except (TypeError, ValueError) as exp:
            raise FedbiomedCertificateError(
                f"{ErrorNumbers.FB619.value}: The certificate could not be read: it is "
                "not a PEM encoded certificate. Register the `.pem` file the component "
                "serves."
            ) from exp
        fingerprint = certificate_fingerprint(certificate)

        # An expired certificate completes no handshake, so registering it would only
        # defer the failure to the connection, where it is reported as a dropped
        # handshake naming no certificate. The date is there to read: the PEM the
        # fingerprint was taken from is the one it is read from.
        expiry = certificate_expiry(certificate)
        now = datetime.now(timezone.utc)
        if expiry <= now:
            raise FedbiomedCertificateError(
                f"{ErrorNumbers.FB619.value}: The certificate expired on "
                f"{expiry:%Y-%m-%d}, so no connection can be established with it. "
                "Request the party it belongs to reissue its certificate, and "
                "register the one it serves then."
            )

        certificate_id = certificate_component_id(certificate)

        if certificate_id is not None:
            if component_id is not None and component_id != certificate_id:
                raise FedbiomedCertificateError(
                    f"{ErrorNumbers.FB619.value}: Given component id `{component_id}` "
                    f"does not match the certificate identity `{certificate_id}`."
                )
            component_id = certificate_id
        elif component_id is None:
            raise FedbiomedCertificateError(
                f"{ErrorNumbers.FB619.value}: The certificate does not embed a "
                "Fed-BioMed identity, so `component_id` must be provided to "
                "register it."
            )

        # gRPC falls back to the Common Name, which holds the component id, not a host
        if (
            self._component_type == ComponentType.NODE.name
            and not certificate_san_names(certificate)
        ):
            raise FedbiomedCertificateError(
                f"{ErrorNumbers.FB619.value}: The certificate states no host: its "
                "Subject Alternative Name carries no host name and no address, so "
                "nothing in it says which server it is valid for. Request the "
                "researcher to reissue its certificate for the hosts nodes reach "
                "it at."
            )

        # Checked and written in one transaction, so no other registration lands
        # between the registry rules and the write
        with self._database.transaction() as session:
            registered = [
                entry.to_dict() for entry in session.scalars(select(CertificateEntry))
            ]
            replaced = self._check_registry(
                registered, fingerprint, component_id, upsert
            )
            session.merge(
                CertificateEntry(component_id=component_id, certificate=certificate)
            )

        # Logged once committed, so every path that grants trust is recorded and
        # nothing else. `replaced` marks an existing pin being overwritten.
        logger.security_event(
            operation="certificate_registered",
            status="success",
            component_id=component_id,
            replaced=replaced,
            **certificate_audit_fields(certificate),
        )

        # Reported here because a node hears about the researcher certificate it pins
        # nowhere else: only the researcher watches its registry for expiries.
        if expiry <= now + timedelta(days=CERTIFICATE_EXPIRY_WARNING_DAYS):
            logger.warning(
                f"Certificate `{component_id}` expires on {expiry:%Y-%m-%d}; "
                "register an updated certificate to avoid connection failures."
            )

        return component_id

    def _check_registry(
        self,
        registered: List[dict],
        fingerprint: bytes,
        component_id: str,
        upsert: bool,
    ) -> bool:
        """Checks a registration against the certificates already registered.

        Args:
            registered: Every certificate registered, as `list` returns them.
            fingerprint: SHA-256 fingerprint of the certificate to register.
            component_id: ID of the component the certificate is registered for.
            upsert: Whether a certificate registered for that component is replaced.

        Returns:
            Whether the registration replaces the component's certificate.

        Raises:
            FedbiomedCertificateError: on a node, another component's certificate is
                registered; the certificate is registered under another component
                id; or the component is registered and `upsert` is not set.
        """
        others = [d for d in registered if d["component_id"] != component_id]

        # A node communicates with a single researcher, so it holds one certificate
        if self._component_type == ComponentType.NODE.name and others:
            names = ", ".join(f"`{d['component_id']}`" for d in others)
            raise FedbiomedCertificateError(
                f"{ErrorNumbers.FB619.value}: This node already has a certificate "
                f"registered for {names}, and the one given belongs to another "
                f"component, `{component_id}`. A node connects to a single researcher, "
                "so it holds only that researcher's certificate: to register this one "
                f"instead, delete the certificate registered for {names} first. "
                "Replacing a registered certificate only applies to the same component."
            )

        # A researcher registers one certificate per node, so the same one
        # under two component ids would identify neither.
        duplicates = [
            d["component_id"]
            for d in others
            if certificate_fingerprint(d["certificate"]) == fingerprint
        ]
        if duplicates:
            names = ", ".join(f"`{d}`" for d in duplicates)
            raise FedbiomedCertificateError(
                f"{ErrorNumbers.FB619.value}: This certificate is already "
                f"registered under {names}, and a certificate identifies a "
                f"single component. Delete that registration, or register a "
                f"certificate of its own for `{component_id}`."
            )

        replaced = len(others) < len(registered)
        if replaced and not upsert:
            raise FedbiomedCertificateError(
                f"{ErrorNumbers.FB619.value}: Component {component_id} already "
                "registered. Please use `upsert=True` or '--upsert' option through CLI"
            )

        return replaced

    @staticmethod
    def generate_self_signed_ssl_certificate(
        certificate_folder,
        component_id: str,
        purpose: str,
        certificate_name: str = "FBM_",
        san: Optional[List[str]] = None,
    ) -> Tuple[str, str]:
        """Creates self-signed certificates

        The subject states who the component is, never where it is reached:
        `CN=<component_id>`, `O=` the organization marking it as Fed-BioMed's. The
        Extended Key Usage declares `purpose`, the single TLS role the component acts
        in.

        Args:
            certificate_folder: The path where certificate files `.pem` and `.key`
                will be saved. Path should be absolute.
            component_id: ID of the component, which the certificate identifies.
            purpose: TLS role the certificate declares, `CERT_PURPOSE_CLIENT` or
                `CERT_PURPOSE_SERVER`.
            certificate_name: Name of the certificate file.
            san: Hosts and IP addresses the component is reached at, which peers
                verify it under. Required for a certificate peers verify by name.

        Returns:
            private_key: Private key file
            public_key: Certificate file

        Raises:
            FedbiomedCertificateError: If the purpose is unknown, if certificate
                directory is invalid, or an error occurs while writing certificate
                files in given path.

        !!! info "Certificate files"
                Certificate files will be saved in the given directory as
                `certificates.key` for private key `certificate.pem` for public key.
        """
        if purpose not in (CERT_PURPOSE_CLIENT, CERT_PURPOSE_SERVER):
            raise FedbiomedCertificateError(
                f"{ErrorNumbers.FB619.value}: Unknown certificate purpose `{purpose}`; "
                f"expected `{CERT_PURPOSE_CLIENT}` or `{CERT_PURPOSE_SERVER}`."
            )

        if not os.path.isabs(certificate_folder):
            raise FedbiomedCertificateError(
                f"{ErrorNumbers.FB619.value}: Certificate path should be absolute: "
                f"{certificate_folder}"
            )

        if not os.path.isdir(certificate_folder):
            raise FedbiomedCertificateError(
                f"{ErrorNumbers.FB619.value}: Certificate path is not valid: {certificate_folder}"
            )

        pkey = rsa.generate_private_key(public_exponent=65537, key_size=2048)

        # The names given and no others. One issued for none — a node's, resolved by
        # fingerprint — carries no SubjectAlternativeName at all.
        san_names = list(dict.fromkeys(entry for entry in san or [] if entry))

        # A peer on this machine dials it by whichever loopback form it holds, and
        # verifies only what the certificate carries: naming one names all three.
        if any(is_loopback_name(name) for name in san_names):
            san_names = list(
                dict.fromkeys([*san_names, "localhost", "127.0.0.1", "::1"])
            )

        # Who the component is, not where: its id, under the organization that marks
        # the certificate as issued by Fed-BioMed.
        name = x509.Name(
            [
                x509.NameAttribute(NameOID.ORGANIZATION_NAME, CERT_ORGANIZATION),
                x509.NameAttribute(NameOID.COMMON_NAME, component_id),
            ]
        )

        builder = (
            x509.CertificateBuilder()
            .subject_name(name)
            .issuer_name(name)
            .public_key(pkey.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(datetime.now(timezone.utc))
            .not_valid_after(datetime.now(timezone.utc) + timedelta(days=5 * 365))
        )

        if purpose == CERT_PURPOSE_SERVER:
            extended_key_usages = [ExtendedKeyUsageOID.SERVER_AUTH]
            key_encipherment = True
        else:
            extended_key_usages = [ExtendedKeyUsageOID.CLIENT_AUTH]
            key_encipherment = False

        builder = (
            builder.add_extension(
                x509.BasicConstraints(ca=False, path_length=None), critical=True
            )
            .add_extension(
                x509.KeyUsage(
                    digital_signature=True,
                    content_commitment=False,
                    key_encipherment=key_encipherment,
                    data_encipherment=False,
                    key_agreement=False,
                    key_cert_sign=False,
                    crl_sign=False,
                    encipher_only=False,
                    decipher_only=False,
                ),
                critical=True,
            )
            .add_extension(x509.ExtendedKeyUsage(extended_key_usages), critical=False)
        )

        if san_names:
            builder = builder.add_extension(
                x509.SubjectAlternativeName([san_entry(name) for name in san_names]),
                critical=False,
            )

        certificate = builder.sign(private_key=pkey, algorithm=hashes.SHA256())

        # Certificate names
        key_file = os.path.join(certificate_folder, f"{certificate_name}.key")
        pem_file = os.path.join(certificate_folder, f"{certificate_name}.pem")

        try:
            # Opened restricted rather than restricted afterwards, so the key is
            # never briefly readable to anyone but the component.
            descriptor = os.open(
                key_file,
                os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
                _PRIVATE_KEY_FILE_MODE,
            )
            with open(descriptor, "wb") as f:
                f.write(
                    pkey.private_bytes(
                        encoding=serialization.Encoding.PEM,
                        format=serialization.PrivateFormat.TraditionalOpenSSL,
                        encryption_algorithm=serialization.NoEncryption(),
                    )
                )
            # `os.open` applies the mode only to a file it creates.
            os.chmod(key_file, _PRIVATE_KEY_FILE_MODE)
        except Exception as e:
            raise FedbiomedCertificateError(
                f"{ErrorNumbers.FB619.value}: Can not write private key: {e}"
            ) from e

        try:
            with open(pem_file, "wb") as f:
                f.write(certificate.public_bytes(serialization.Encoding.PEM))
        except Exception as e:
            raise FedbiomedCertificateError(
                f"{ErrorNumbers.FB619.value}: Can not write certificate: {e}"
            ) from e

        return key_file, pem_file


def generate_component_certificate(
    component_type: str,
    component_id: str,
    folder: str,
    name: str,
    host: Optional[str] = None,
    extra_san: Optional[List[str]] = None,
) -> Tuple[str, str]:
    """Issues the certificate a component serves, as its type calls for.

    Both the TLS role and the hosts the certificate is issued for follow from the
    component type alone, so every caller issuing on a component's behalf — its
    creation, the CLI, the GUI — produces the same certificate: a researcher
    serves and is verified by name, so it is issued for the host it is reached at;
    a node dials and is resolved by fingerprint, so it is issued for no host.

    Args:
        component_type: Type of the component the certificate identifies, `NODE`
            or `RESEARCHER`.
        component_id: ID of the component, which the certificate identifies.
        folder: Absolute path the `.key` and `.pem` files are written in.
        name: Base name shared by both files.
        host: Host the component is reached at, required for a researcher.
        extra_san: Further hosts and addresses a researcher is reached at.

    Returns:
        key_file: The path where private key file is saved
        pem_file: The path where public key file is saved

    Raises:
        FedbiomedCertificateError: the component type is neither `NODE` nor
            `RESEARCHER`; a host is given for a component whose certificate names
            none, or missing for one whose certificate needs it; or the files
            cannot be written.
    """
    component_type = _validated_component_type(component_type)

    if component_type == ComponentType.NODE.name:
        if host or extra_san:
            raise FedbiomedCertificateError(
                f"{ErrorNumbers.FB619.value}: A node is never verified by name, so "
                "its certificate is issued for no host and takes none."
            )
        san = None
    else:
        if not host:
            raise FedbiomedCertificateError(
                f"{ErrorNumbers.FB619.value}: A researcher is verified by name, so "
                "its certificate is issued for the host nodes reach it at, which "
                "has to be given."
            )
        san = [host, *(extra_san or [])]

    return CertificateManager.generate_self_signed_ssl_certificate(
        certificate_folder=folder,
        certificate_name=name,
        component_id=component_id,
        purpose=_COMPONENT_PURPOSE[component_type],
        san=san,
    )


def generate_certificate(
    root,
    component_id,
    component_type: str,
    prefix: Optional[str] = None,
    host: Optional[str] = None,
) -> Tuple[str, str]:
    """Issues a component its certificate, under its own root, at creation.

    Refuses to replace one already there: the private key that goes with it is the
    component's identity, and the parties it talks to registered the certificate.

    Args:
        root: Root directory of the component.
        component_id: ID of the component for which the certificate will be generated
        component_type: Type of that component, which decides what the certificate
            declares and which hosts it is issued for.
        prefix: Base name shared by the certificate files.
        host: Host the component is reached at, required for a researcher.

    Returns:
        key_file: The path where private key file is saved
        pem_file: The path where public key file is saved

    Raises:
        FedbiomedCertificateError: If certificate directory for the component has already
            `certificate.pem` or `certificate.key` files generated; if the component
            type is neither `NODE` nor `RESEARCHER`; or if a host is given for a
            component whose certificate names none, or missing for one that needs it.
    """

    certificate_path = os.path.join(root, CERTS_FOLDER_NAME)

    if os.path.isdir(certificate_path) and (
        os.path.isfile(os.path.join(certificate_path, "certificate.key"))
        or os.path.isfile(os.path.join(certificate_path, "certificate.pem"))
    ):
        raise FedbiomedCertificateError(
            f"{ErrorNumbers.FB619.value}: Certificate generation is aborted. Directory "
            f"{certificate_path} has already certificates. Please remove those files to "
            "regenerate"
        )

    os.makedirs(certificate_path, exist_ok=True)

    return generate_component_certificate(
        component_type=component_type,
        component_id=component_id,
        folder=certificate_path,
        name=prefix if prefix else "",
        host=host,
    )
