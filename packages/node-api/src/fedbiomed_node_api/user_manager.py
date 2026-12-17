# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

"""GUI accounts and the requests to open one, in the node database."""

from hashlib import sha512
from typing import Any, Dict, List, Optional

from fedbiomed.common.db import DatabaseEntry, get_database
from fedbiomed.common.logger import logger
from fedbiomed.node.db_entries import utc_iso
from sqlalchemy import select

from .db_entries import UserEntry, UserRequestEntry


class UserManager:
    """Manages the GUI accounts and the requests to open one.

    Passwords are hashed and checked here only. Each database access runs in one
    transaction of the node's database.
    """

    # Tables this manager owns; the only ones it reads or writes
    MODELS = (UserEntry, UserRequestEntry)
    # Left out of the rows given to the routes
    _HIDDEN_FIELDS = ("password_hash",)

    def __init__(self, db: str) -> None:
        """Initialize with the node's database, creating the missing `MODELS` tables.

        Args:
            db: Path of the node's database file, as in its config.
        """
        self._database = get_database(db)
        self._database.create_tables(self.MODELS)

    @staticmethod
    def _hash(password: str) -> str:
        return sha512(password.encode("utf-8")).hexdigest()

    @classmethod
    def _shown(cls, entry: DatabaseEntry) -> Dict[str, Any]:
        """The row as given to the routes, without its hidden fields."""
        row = entry.to_dict()
        for field in cls._HIDDEN_FIELDS:
            row.pop(field, None)
        return row

    def add_default_admin(self, email: str, password: str) -> None:
        """Adds an admin account with these credentials if there is no admin."""
        admin = UserEntry(
            user_email=email,
            password_hash=self._hash(password),
            user_name="System",
            user_surname="Admin",
            user_role=UserEntry.Role.ADMIN.value,
            creation_date=utc_iso(),
        )
        with self._database.transaction() as session:
            has_admin = session.scalars(
                select(UserEntry).where(
                    UserEntry.user_role == UserEntry.Role.ADMIN.value
                )
            ).first()
            if has_admin is None:
                session.add(admin)

        if has_admin is None:
            logger.info("No admin found, default admin account created")

    def list_users(self) -> List[Dict[str, Any]]:
        with self._database.transaction() as session:
            return [self._shown(user) for user in session.scalars(select(UserEntry))]

    def get_user(self, user_id: str) -> Optional[Dict[str, Any]]:
        with self._database.transaction() as session:
            user = session.get(UserEntry, user_id)
            return None if user is None else self._shown(user)

    def get_user_by_email(self, email: str) -> Optional[Dict[str, Any]]:
        with self._database.transaction() as session:
            user = session.scalars(
                select(UserEntry).where(UserEntry.user_email == email)
            ).one_or_none()
            return None if user is None else self._shown(user)

    def check_password(self, email: str, password: str) -> Optional[Dict[str, Any]]:
        """The account of `email` if `password` is its password, else None."""
        password_hash = self._hash(password)
        with self._database.transaction() as session:
            user = session.scalars(
                select(UserEntry).where(UserEntry.user_email == email)
            ).one_or_none()
            if user is None or user.password_hash != password_hash:
                return None
            return self._shown(user)

    def add_user(
        self, email: str, password: str, name: str, surname: str
    ) -> Dict[str, Any]:
        """Adds an account with the user role; returns it."""
        user = UserEntry(
            user_email=email,
            password_hash=self._hash(password),
            user_name=name,
            user_surname=surname,
            user_role=UserEntry.Role.USER.value,
            creation_date=utc_iso(),
        )
        with self._database.transaction() as session:
            session.add(user)
            return self._shown(user)

    def remove_user(self, user_id: str) -> Optional[Dict[str, Any]]:
        """Removes an account; returns it, or None if there is none."""
        with self._database.transaction() as session:
            user = session.get(UserEntry, user_id)
            if user is None:
                return None
            session.delete(user)
            return self._shown(user)

    def set_password(self, user_id: str, password: str) -> Optional[Dict[str, Any]]:
        """Replaces an account's password; returns the account, or None if none."""
        password_hash = self._hash(password)
        with self._database.transaction() as session:
            user = session.get(UserEntry, user_id)
            if user is None:
                return None
            user.password_hash = password_hash
            return self._shown(user)

    def set_role(self, user_id: str, role: int) -> Optional[Dict[str, Any]]:
        """Changes an account's role (a `UserEntry.Role` value); returns it, or None."""
        with self._database.transaction() as session:
            user = session.get(UserEntry, user_id)
            if user is None:
                return None
            user.user_role = role
            return self._shown(user)

    def record_login(self, user_id: str) -> None:
        with self._database.transaction() as session:
            user = session.get(UserEntry, user_id)
            if user is not None:
                user.last_login = utc_iso()

    def add_request(
        self, email: str, password: str, name: str, surname: str
    ) -> Dict[str, Any]:
        """Adds a request for an account with the user role; returns it."""
        request = UserRequestEntry(
            user_email=email,
            password_hash=self._hash(password),
            user_name=name,
            user_surname=surname,
            user_role=UserEntry.Role.USER.value,
            request_status=UserRequestEntry.Status.NEW.value,
            creation_date=utc_iso(),
        )
        with self._database.transaction() as session:
            session.add(request)
            return self._shown(request)

    def list_requests(self) -> List[Dict[str, Any]]:
        with self._database.transaction() as session:
            return [
                self._shown(request)
                for request in session.scalars(select(UserRequestEntry))
            ]

    def get_request(self, request_id: str) -> Optional[Dict[str, Any]]:
        with self._database.transaction() as session:
            request = session.get(UserRequestEntry, request_id)
            return None if request is None else self._shown(request)

    def approve_request(self, request_id: str) -> Optional[Dict[str, Any]]:
        """Turns a request into an account; returns the account, or None if none."""
        now = utc_iso()
        with self._database.transaction() as session:
            request = session.get(UserRequestEntry, request_id)
            if request is None:
                return None
            user = UserEntry(
                user_email=request.user_email,
                password_hash=request.password_hash,
                user_name=request.user_name,
                user_surname=request.user_surname,
                user_role=request.user_role,
                creation_date=now,
            )
            session.add(user)
            session.delete(request)
            return self._shown(user)

    def reject_request(self, request_id: str) -> Optional[Dict[str, Any]]:
        """Marks a request rejected; returns it, or None if there is none."""
        with self._database.transaction() as session:
            request = session.get(UserRequestEntry, request_id)
            if request is None:
                return None
            request.request_status = UserRequestEntry.Status.REJECTED.value
            return self._shown(request)
