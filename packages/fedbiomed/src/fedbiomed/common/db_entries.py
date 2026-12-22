# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

"""
ORM models of the tables both the node and the researcher hold.

Each `*Entry` class maps a table; an instance is one row of it.
"""

from typing import Any

from sqlalchemy import JSON, CheckConstraint
from sqlalchemy.orm import Mapped, mapped_column

from fedbiomed.common.constants import SecaggElementTypes
from fedbiomed.common.db import DatabaseEntry


class CertificateEntry(DatabaseEntry):
    """Certificate of a peer component, trusted to authenticate it."""

    __tablename__ = "Certificates"
    # The certificate manager logs registrations and deletions naming the
    # certificate; the researcher reads the table at each handshake
    __security_log__ = DatabaseEntry.SecurityLog.NONE

    component_id: Mapped[str] = mapped_column(primary_key=True)
    # PEM encoded
    certificate: Mapped[str]


class SecaggEntry(DatabaseEntry):
    """Secure aggregation element of an experiment, set up with the other parties."""

    __tablename__ = "SecaggElements"
    __table_args__ = (
        CheckConstraint(
            f"secagg_elem IN ({', '.join(str(e.value) for e in SecaggElementTypes)})",
            name="ck_SecaggElements_secagg_elem",
        ),
    )
    __sensitive_fields__ = ("context",)

    secagg_id: Mapped[str] = mapped_column(primary_key=True)
    secagg_version: Mapped[str]
    # A `SecaggElementTypes` value
    secagg_elem: Mapped[int]
    parties: Mapped[list[str]] = mapped_column(JSON)
    experiment_id: Mapped[str]
    # Server key share, or Diffie-Hellman secrets as node ID → base64 key
    context: Mapped[dict[str, Any]] = mapped_column(JSON)
