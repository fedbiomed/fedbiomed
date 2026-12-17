# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

"""Values shared by the GUI routes and tables."""

from fedbiomed.common.constants import _BaseEnum


class UserRoleType(int, _BaseEnum):
    """Enumeration class, used to characterize the role of a GUI user

    Attributes:
        ADMIN: User with Admin role
        USER: Simple user
    """

    ADMIN = 1
    USER = 2


class UserRequestStatus(str, _BaseEnum):
    """Enumeration class, used to characterize the status for user registration requests

    Attributes:
        NEW: New user registration
        REJECTED: Rejected status
    """

    NEW = "NEW"
    REJECTED = "REJECTED"
