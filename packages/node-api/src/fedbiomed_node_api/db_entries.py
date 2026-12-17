# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

"""
ORM models of the GUI tables, held in the node database.

Each `*Entry` class maps a table; an instance is one row of it.
"""

import uuid

from fedbiomed.common.constants import UserRequestStatus, UserRoleType
from fedbiomed.common.db import DatabaseEntry
from fedbiomed.common.db_entries import checked_enum
from sqlalchemy import CheckConstraint
from sqlalchemy.orm import Mapped, mapped_column

# `UserRoleType` values are numbers, which `checked_enum` does not hold
_USER_ROLE_CHECK = (
    f"user_role IN ({', '.join(str(role.value) for role in UserRoleType)})"
)


class UserEntry(DatabaseEntry):
    """Account that signs in to the GUI."""

    __tablename__ = "Users"
    __table_args__ = (CheckConstraint(_USER_ROLE_CHECK),)
    # Reads are done for each request of an admin
    __security_log__ = DatabaseEntry.SecurityLog.WRITES
    __sensitive_fields__ = ("password_hash",)

    user_id: Mapped[str] = mapped_column(
        primary_key=True, default_factory=lambda: f"user_{uuid.uuid4()}"
    )
    # Signs the user in, so names one account only
    user_email: Mapped[str] = mapped_column(unique=True)
    password_hash: Mapped[str]
    user_name: Mapped[str]
    user_surname: Mapped[str]
    # A `UserRoleType` value
    user_role: Mapped[int]
    # UTC ISO-8601 strings, which compare in time order
    creation_date: Mapped[str]
    last_login: Mapped[str | None] = mapped_column(default=None)


class UserRequestEntry(DatabaseEntry):
    """Request to open a GUI account, which an admin approves or rejects."""

    __tablename__ = "Requests"
    __table_args__ = (CheckConstraint(_USER_ROLE_CHECK),)
    __sensitive_fields__ = ("password_hash",)

    request_id: Mapped[str] = mapped_column(
        primary_key=True, default_factory=lambda: f"request_{uuid.uuid4()}"
    )
    user_email: Mapped[str]
    password_hash: Mapped[str]
    user_name: Mapped[str]
    user_surname: Mapped[str]
    # A `UserRoleType` value, given to the account once approved
    user_role: Mapped[int]
    request_status: Mapped[str] = mapped_column(checked_enum(UserRequestStatus))
    # UTC ISO-8601 string
    creation_date: Mapped[str]
