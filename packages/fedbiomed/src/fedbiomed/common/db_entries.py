# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

"""
ORM models of the tables both the node and the researcher hold.

Each `*Entry` class maps a table; an instance is one row of it.
"""

from sqlalchemy.orm import Mapped, mapped_column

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
