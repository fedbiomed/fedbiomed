# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

"""Manages training plan approval for a node."""

import hashlib
import os
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple, Union

from python_minifier import minify
from sqlalchemy import false, select
from tabulate import tabulate

from fedbiomed.common.constants import (
    ErrorNumbers,
    TrainingPlanApprovalStatus,
    TrainingPlanStatus,
)
from fedbiomed.common.db import get_database
from fedbiomed.common.exceptions import FedbiomedTrainingPlanSecurityManagerError
from fedbiomed.common.logger import logger
from fedbiomed.common.message import (
    ApprovalReply,
    ApprovalRequest,
    TrainingPlanStatusReply,
    TrainingPlanStatusRequest,
)
from fedbiomed.node.db_entries import TrainingPlanEntry


class TrainingPlanSecurityManager:
    """Manages training plan approval for a node.

    Each database access runs in one transaction of the node's database.
    """

    _HASHING_ALGORITHM = "SHA256"
    # Tables this manager owns; the only ones it reads or writes
    MODELS = (TrainingPlanEntry,)

    def __init__(
        self,
        db: str,
        node_id: str,
        node_name: str,
        tp_approval: bool = False,
    ) -> None:
        """Initialize with the node's database, creating the missing `MODELS` tables.

        Args:
            db: Path of the node's database file, as in its config.
            node_id: ID of the active node.
            node_name: Name of the active node.
            tp_approval: True if training plan approval is requested
        """

        self._node_id = node_id
        self._node_name = node_name

        self._tp_approval = tp_approval
        self._database = get_database(db)
        self._database.create_tables(self.MODELS)

        self._tags_to_remove = ["hash", "date_modified", "date_created"]

    @staticmethod
    def _utc_iso(timestamp: Optional[float] = None) -> str:
        """UTC ISO-8601 string of `timestamp`, or of now."""
        moment = datetime.fromtimestamp(
            time.time() if timestamp is None else timestamp, timezone.utc
        )
        return moment.replace(microsecond=0).isoformat().replace("+00:00", "Z")

    def _create_hash(self, source: str, from_string: bool = False):
        """Creates hash with given training plan

        Args:
            source: Training plan source code, or path to training plan file
            from_string: if True `source` is the code, if False it is the path of the file to read
        Raises:
            FedbiomedTrainingPlanSecurityManagerError: bad argument type
            FedbiomedTrainingPlanSecurityManagerError: file cannot be open
            FedbiomedTrainingPlanSecurityManagerError: file cannot be minified
        """

        if not isinstance(source, str):
            raise FedbiomedTrainingPlanSecurityManagerError(
                ErrorNumbers.FB606.value
                + f": {source} is not a path or string containing codes"
            )

        if not from_string:
            try:
                with open(source, "r") as training_plan:
                    source = training_plan.read()
            except FileNotFoundError as e:
                raise FedbiomedTrainingPlanSecurityManagerError(
                    ErrorNumbers.FB606.value
                    + f": training plan file {source} not found on system"
                ) from e
            except PermissionError as e:
                raise FedbiomedTrainingPlanSecurityManagerError(
                    ErrorNumbers.FB606.value
                    + f": cannot open training plan file {source} due"
                    + " to unsatisfactory privilege"
                ) from e
            except OSError as e:
                raise FedbiomedTrainingPlanSecurityManagerError(
                    ErrorNumbers.FB606.value
                    + f": cannot open training plan file {source} "
                    + "(file might have been corrupted)"
                ) from e

        # Minify training plan file using python_minifier module
        try:
            mini_content = minify(
                source,
                remove_annotations=False,
                combine_imports=False,
                remove_pass=False,
                hoist_literals=False,
                remove_object_base=True,
                rename_locals=False,
            )
        except Exception as err:
            # minify doesn't provide any specific exception
            raise FedbiomedTrainingPlanSecurityManagerError(
                ErrorNumbers.FB606.value + f": cannot minify source code details: {err}"
            ) from err
        hashing = hashlib.sha256()

        # Create hash from training plan minified training plan content and encoded as `utf-8`
        hashing.update(mini_content.encode("utf-8"))

        return hashing.hexdigest(), self._HASHING_ALGORITHM, source

    def _find(self, *conditions) -> Optional[Dict[str, Any]]:
        """Training plan matching `conditions`, or None."""
        with self._database.transaction() as session:
            entry = session.scalars(
                select(TrainingPlanEntry).where(*conditions)
            ).one_or_none()
            return None if entry is None else entry.to_dict()

    def register_training_plan(
        self,
        name: str,
        description: str,
        path: str,
        training_plan_type: str = TrainingPlanStatus.REGISTERED.value,
        training_plan_id: Optional[str] = None,
        researcher_id: Optional[str] = None,
    ) -> str:
        """Approves/registers training plan file through CLI.

        Args:
            name: Training plan file name. The name should be unique. Otherwise, methods
                throws an Exception FedbiomedTrainingPlanSecurityManagerError
            description: Description for training plan file.
            path: Exact path for the training plan that will be registered
            training_plan_type: `registered` for an administrator's local registration,
                or `requested` for a researcher submission.
            training_plan_id: Pre-defined id for training plan. Default is None. When it is None method
                creates unique id for the training plan.
            researcher_id: ID of the researcher who is owner/requester of the training plan file

        Returns:
            The ID of registered training plan

        Raises:
            FedbiomedTrainingPlanSecurityManagerError: `training_plan_type` is not `registered` or `requested`
            FedbiomedError: FB634, the name or the code is the one of a training plan in database
        """

        # Check training plan type is valid
        if training_plan_type not in TrainingPlanStatus.list():
            raise FedbiomedTrainingPlanSecurityManagerError(
                f"Unknown training plan (training_plan_type) type: {training_plan_type}"
            )

        training_plan_hash, algorithm, source = self._create_hash(path)
        now = self._utc_iso()
        entry = TrainingPlanEntry.from_dict(
            dict(
                training_plan_id=training_plan_id,
                name=name,
                description=description,
                hash=training_plan_hash,
                training_plan=source,
                training_plan_type=training_plan_type,
                training_plan_status=TrainingPlanApprovalStatus.APPROVED.value,
                algorithm=algorithm,
                researcher_id=researcher_id,
                date_created=self._utc_iso(os.path.getctime(path)),
                date_modified=self._utc_iso(os.path.getmtime(path)),
                date_registered=now,
                date_last_action=now,
            )
        )
        # The entry is not readable once its transaction ends
        training_plan_id = entry.training_plan_id

        with self._database.transaction() as session:
            session.add(entry)
        return training_plan_id

    def check_training_plan_status(
        self,
        training_plan_source: str,
        state: Union[TrainingPlanApprovalStatus, TrainingPlanStatus, None],
    ) -> Tuple[bool, Optional[Dict[str, Any]]]:
        """Checks whether training plan exists in database and has the specified status.

        Sends a query to database to search for hash of requested training plan.
        If the hash matches with one of the
        training plans hashes in the DB, and if training plan has the specified status {approved, rejected, pending}
        or training_plan_type {registered, requested}.

        Args:
            training_plan_source: The source code of requested training plan
            state: training plan status or training plan type, to check against training plan. `None` accepts
                any training plan status or type.

        Returns:
            A tuple (is_status, training plan) where

                - status: Whether training plan exists in database
                    with specified status (returns True) or not (False)
                - training_plan: Dictionary containing fields
                    related to the training plan. If database search request failed,
                    returns None instead.

        Raises:
            FedbiomedTrainingPlanSecurityManagerError: bad argument type or value
        """

        # Create hash for requested training plan
        req_training_plan_hash, *_ = self._create_hash(
            training_plan_source, from_string=True
        )

        # Match the code hash, optionally restricted to a status or a type.
        conditions = [TrainingPlanEntry.hash == req_training_plan_hash]
        if isinstance(state, TrainingPlanApprovalStatus):
            conditions.append(TrainingPlanEntry.training_plan_status == state.value)
        elif isinstance(state, TrainingPlanStatus):
            conditions.append(TrainingPlanEntry.training_plan_type == state.value)
        elif state is not None:
            raise FedbiomedTrainingPlanSecurityManagerError(
                f"{ErrorNumbers.FB606.value} + status should be either TrainingPlanApprovalStatus or "
                f"TrainingPlanStatus, but got {type(state)}"
            )

        training_plan = self._find(*conditions)
        return training_plan is not None, training_plan

    def get_training_plan_by_name(
        self, training_plan_name: str
    ) -> Union[Dict[str, Any], None]:
        """Gets training plan from database, by its name

        Args:
            training_plan_name: name of the training plan entry to search in the database

        Returns:
            training plan entry found in the database matching `training_plan_name`. Otherwise, returns None.
        """

        return self._find(TrainingPlanEntry.name == training_plan_name)

    def get_training_plan_from_database(
        self, training_plan: str
    ) -> Union[Dict[str, Any], None]:
        """Gets training plan from database, by its hash

        !!! info "Training plan file MUST be a *.txt file."

        Args:
            training_plan: training plan source code, in order to compute its hash.

        Returns:
            Training plan entry found in the dataset if query in database succeed. Otherwise, returns
            None.

        Raises:
            FedbiomedTrainingPlanSecurityManagerError: bad argument type
        """

        req_training_plan_hash, *_ = self._create_hash(training_plan, from_string=True)
        return self._find(TrainingPlanEntry.hash == req_training_plan_hash)

    def get_training_plan_by_id(
        self, training_plan_id: str, secure: bool = True
    ) -> Union[Dict[str, Any], None]:
        """Get a training plan in database given his `training_plan_id`.

        This method is not used within the library source code but it is used for Fed-BioMed GUI.

        Args:
            training_plan_id: id of the training plan to pick from the database
            secure: if `True` then strip some security sensitive fields

        Returns:
            training plan entry from database through a query based on the training plan_id.
            If there is no training plan matching [`training_plan_id`], returns None
        """

        training_plan = self._find(
            TrainingPlanEntry.training_plan_id == training_plan_id
        )

        if training_plan and secure:
            self._remove_sensible_keys_from_request(training_plan)

        return training_plan

    def reply_training_plan_approval_request(self, request: ApprovalRequest):
        """Submits a training plan file (TrainingPlan) for approval. Needs an action from Node

        Args:
            request: approval request message, received from Researcher
        """

        reply: Dict[str, Any] = {
            "researcher_id": request.researcher_id,
            "request_id": request.request_id,
            "node_id": self._node_id,
            "node_name": self._node_name,
            "message": "",
            "status": 0,  # HTTP status (set by default to 0, non-existing HTTP status code)
        }

        # A requested training plan is named after its ID
        training_plan_id = "training_plan_" + str(uuid.uuid4())
        reply.update({"training_plan_id": training_plan_id})

        try:
            training_plan_hash, hash_algo, _ = self._create_hash(
                request.training_plan, from_string=True
            )
        except FedbiomedTrainingPlanSecurityManagerError as exp:
            logger.error(f"Error while training plan approval request {exp}")
            reply.update(
                {
                    "message": "Can not check whether training plan has already be registered or not due to error",
                    "success": False,
                }
            )

            return ApprovalReply(**reply)

        now = self._utc_iso()
        try:
            # Checks and adds the training plan in one transaction
            with self._database.transaction() as session:
                existing_status = session.scalar(
                    select(TrainingPlanEntry.training_plan_status).where(
                        TrainingPlanEntry.hash == training_plan_hash
                    )
                )
                if existing_status is None:
                    session.add(
                        TrainingPlanEntry(
                            training_plan_id=training_plan_id,
                            name=training_plan_id,
                            description=request.description,
                            hash=training_plan_hash,
                            training_plan=request.training_plan,
                            training_plan_type=TrainingPlanStatus.REQUESTED.value,
                            training_plan_status=TrainingPlanApprovalStatus.PENDING.value,
                            algorithm=hash_algo,
                            date_created=now,
                            date_modified=now,
                            date_registered=now,
                            researcher_id=request.researcher_id,
                        )
                    )
        except Exception as err:
            logger.error(f"Cannot add training plan in database due to error : {err}")
            reply.update(
                {
                    "message": "Cannot add training plan into database due to error",
                    "success": False,
                }
            )
            return ApprovalReply(**reply)

        if existing_status is None:
            logger.debug("Training plan successfully received by Node for approval")
        elif existing_status == TrainingPlanApprovalStatus.PENDING.value:
            reply.update(
                {
                    "message": "Training plan already sent for Approval (status Pending). "
                    "Please wait for Node approval."
                }
            )
        elif existing_status == TrainingPlanApprovalStatus.APPROVED.value:
            reply.update(
                {
                    "message": f"Training plan '{request.description}' is already Approved. Ready "
                    "to train on this training plan."
                }
            )
        else:
            reply.update(
                {"message": "Training plan already exists in database. Aborting"}
            )

        reply.update({"success": True})

        # Send training plan approval acknowledge answer to researcher
        return ApprovalReply(**reply)

    def reply_training_plan_status_request(self, request: TrainingPlanStatusRequest):
        """Returns requested training plan file status {approved, rejected, pending}
        and sends TrainingPlanStatusReply to researcher.

        Called directly from Node.py when it receives TrainingPlanStatusRequest.

        Args:
            request: Message that is received from researcher.
                Formatted as TrainingPlanStatusRequest
        """

        # Main header for the training plan status request
        reply: Dict[str, Any] = {
            "researcher_id": request.researcher_id,
            "request_id": request.request_id,
            "node_id": self._node_id,
            "node_name": self._node_name,
            "experiment_id": request.experiment_id,
            "approval_obligation": True,
            "training_plan": request.training_plan,
            "training_plan_id": None,
        }

        try:
            training_plan = self.get_training_plan_from_database(request.training_plan)
            if training_plan is not None:
                training_plan_status = training_plan.get(
                    "training_plan_status", "Not Registered"
                )
                reply.update(
                    {"training_plan_id": training_plan.get("training_plan_id", None)}
                )
            else:
                training_plan_status = "Not Registered"

            reply.update({"success": True, "status": training_plan_status})
            if self._tp_approval:
                if training_plan_status == TrainingPlanApprovalStatus.APPROVED.value:
                    msg = "Training plan has been approved by the node, training can start"
                elif training_plan_status == TrainingPlanApprovalStatus.PENDING.value:
                    msg = "Training plan is pending: waiting for a review"
                elif training_plan_status == TrainingPlanApprovalStatus.REJECTED.value:
                    msg = "Training plan has been rejected by the node, training is not possible"
                else:
                    msg = f"Unknown training plan not in database (status {training_plan_status})"
                reply.update({"msg": msg})

            else:
                reply.update(
                    {
                        "approval_obligation": False,
                        "msg": "This node does not require training plan approval (maybe for debugging purposes).",
                    }
                )

        # Catch all exception to be able send reply back to researcher
        except Exception as exp:
            logger.error(exp)
            reply.update(
                {
                    "success": False,
                    "status": "Error",
                    "msg": f"{ErrorNumbers.FB606.value}: Cannot check if training plan has been registered due "
                    "to an internal error",
                }
            )

        return TrainingPlanStatusReply(**reply)

    def update_training_plan_hash(self, training_plan_id: str, path: str) -> bool:
        """Updates an existing training plan entry in training plan database.

        The training plan entry to update is indicated by its `training_plan_id`
        The new training plan file for the training plan is specified from `path`.

        Args:
            training_plan_id: id of the training plan to update
            path: path where new training plan file is stored

        Returns:
            Currently always returns True.

        Raises:
            FedbiomedTrainingPlanSecurityManagerError: training plan not in database
            FedbiomedError: FB634, the new code is the one of another training plan in database
        """

        hash_, algorithm, source = self._create_hash(path)
        date_modified = self._utc_iso(os.path.getmtime(path))
        date_created = self._utc_iso(os.path.getctime(path))
        now = self._utc_iso()

        with self._database.transaction() as session:
            training_plan = session.get(TrainingPlanEntry, training_plan_id)
            if training_plan is None:
                raise FedbiomedTrainingPlanSecurityManagerError(
                    ErrorNumbers.FB606.value
                    + f": training plan with id {training_plan_id} not found in database"
                )
            training_plan.hash = hash_
            training_plan.algorithm = algorithm
            training_plan.date_modified = date_modified
            training_plan.date_created = date_created
            training_plan.date_last_action = now
            training_plan.training_plan = source

        return True

    def _update_training_plan_status(
        self,
        training_plan_id: str,
        training_plan_status: TrainingPlanApprovalStatus,
        notes: Union[str, None] = None,
    ) -> bool:
        """Updates training plan entry ([`training_plan_status`] field) for a given [`training_plan_id`] in the database

        Args:
            training_plan_id: id of the training_plan
            training_plan_status: new training plan status {approved, rejected, pending}
            notes: additional notes to enter into the database, explaining why training plan
                has been approved or rejected for instance. Defaults to None.

        Returns:
            True: currently always returns True

        Raises:
            FedbiomedTrainingPlanSecurityManagerError: training plan not in database
        """

        now = self._utc_iso()
        with self._database.transaction() as session:
            training_plan = session.get(TrainingPlanEntry, training_plan_id)

            if training_plan is None:
                raise FedbiomedTrainingPlanSecurityManagerError(
                    f"{ErrorNumbers.FB606.value}: no training plan matches provided training_plan_id {training_plan_id}"
                )

            unchanged = training_plan.training_plan_status == training_plan_status.value
            if not unchanged:
                training_plan.training_plan_status = training_plan_status.value
                training_plan.date_last_action = now
                training_plan.notes = notes

        # Logged once the transaction ends: a log handler may send it to the researcher
        if unchanged:
            logger.warning(
                f" training plan {training_plan_id} has already the following training plan status "
                f"{training_plan_status.value}"
            )
            return True

        logger.info(
            f"Training plan {training_plan_id} status changed to {training_plan_status.value} !"
        )
        return True

    def approve_training_plan(
        self, training_plan_id: str, extra_notes: Union[str, None] = None
    ) -> bool:
        """Approves a training plan stored into the database given its [`training_plan_id`]

        Args:
            training_plan_id: id of the training plan.
            extra_notes: notes detailing why training plan has been approved. Defaults to None.

        Returns:
            Currently always returns True
        """
        res = self._update_training_plan_status(
            training_plan_id, TrainingPlanApprovalStatus.APPROVED, extra_notes
        )
        return res

    def reject_training_plan(
        self, training_plan_id: str, extra_notes: Union[str, None] = None
    ) -> bool:
        """Rejects a training plan stored into the database given its [`training_plan_id`]

        Args:
            training_plan_id: id of the training plan.
            extra_notes: notes detailing why training plan has been rejected. Defaults to None.

        Returns:
            Currently always returns True
        """
        res = self._update_training_plan_status(
            training_plan_id, TrainingPlanApprovalStatus.REJECTED, extra_notes
        )
        return res

    def delete_training_plan(self, training_plan_id: str) -> bool:
        """Removes training plan file from database.

        Only removes `registered` and `requested` type of training plans from the database.
        Does not remove the corresponding training plan file from the disk.

        Args:
            training_plan_id: The id of the registered training plan.

        Returns:
            Currently always returns True.

        Raises:
            FedbiomedTrainingPlanSecurityManagerError: training plan not in database
        """

        with self._database.transaction() as session:
            training_plan = session.get(TrainingPlanEntry, training_plan_id)

            if training_plan is None:
                raise FedbiomedTrainingPlanSecurityManagerError(
                    ErrorNumbers.FB606.value
                    + f": training plan {training_plan_id} not in database"
                )

            session.delete(training_plan)

        return True

    def list_training_plans(
        self,
        sort_by: Union[str, None] = None,
        select_status: Union[
            None, TrainingPlanApprovalStatus, List[TrainingPlanApprovalStatus]
        ] = None,
        verbose: bool = True,
        search: Union[dict, None] = None,
    ) -> List[Dict[str, Any]]:
        """Lists training plans

        Args:
            sort_by: when specified, sort results by alphabetical order,
                provided sort_by is an entry in the database.
            select_status: filter list by training plan status or list of training plan statuses
            verbose: When it is True, print list of training plan in tabular format.
                Default is True.
            search: Dictionary that contains `text` property to declare the text that will be search and `by`
                property to declare text will be search on which field. Matches the fields that
                start with `text`, ignoring case.

        Returns:
            A list of training plans. Each training plan is in fact a dictionary
                containing fields (note that following fields are removed :
                'hash', dates due to privacy reasons).
        """

        columns = TrainingPlanEntry.__table__.columns
        query = select(TrainingPlanEntry)

        if select_status:
            # filtering training plan based on their status
            if not isinstance(select_status, list):
                # convert everything into a list
                select_status = [select_status]

            _status_values = [
                x.value
                for x in select_status
                if isinstance(x, TrainingPlanApprovalStatus)
            ]
            query = query.where(
                TrainingPlanEntry.training_plan_status.in_(_status_values)
            )

        if search:
            if search["by"] in columns:
                query = query.where(
                    columns[search["by"]].istartswith(search["text"], autoescape=True)
                )
            else:
                # No training plan has this field
                query = query.where(false())

        if sort_by is not None:
            if sort_by in columns and sort_by not in self._tags_to_remove:
                query = query.order_by(columns[sort_by].nulls_last())
            else:
                logger.warning(f"Field {sort_by} is not available in dataset")

        with self._database.transaction() as session:
            training_plans = [entry.to_dict() for entry in session.scalars(query)]

        # Drop some keys for security reasons
        for doc in training_plans:
            self._remove_sensible_keys_from_request(doc)

        if verbose:
            print(
                tabulate(
                    [
                        {k: v for k, v in tp.items() if k != "training_plan"}
                        for tp in training_plans
                    ],
                    headers="keys",
                )
            )

        return training_plans

    def _remove_sensible_keys_from_request(self, doc: Dict[str, Any]):
        # Drop some keys for security reasons

        for tag_to_remove in self._tags_to_remove:
            if tag_to_remove in doc:
                doc.pop(tag_to_remove)
