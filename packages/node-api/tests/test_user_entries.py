import fedbiomed.common.db as db_mod
import pytest
from fedbiomed.common.db import get_database
from fedbiomed.common.exceptions import FedbiomedError
from fedbiomed_node_api.db_entries import UserEntry, UserRequestEntry
from sqlalchemy import select


@pytest.fixture
def database(tmp_path):
    database = get_database(str(tmp_path / "node.sqlite"))
    database.create_tables([UserEntry, UserRequestEntry])
    return database


@pytest.fixture
def security_events(monkeypatch):
    events = []
    monkeypatch.setattr(
        db_mod.logger, "security_event", lambda **fields: events.append(fields)
    )
    return events


def _user(**overrides):
    return {
        "user_id": "user_1",
        "user_email": "user@example.org",
        "password_hash": "hash",
        "user_name": "Name",
        "user_surname": "Surname",
        "user_role": 2,
        "creation_date": "2026-12-17T10:00:00Z",
        **overrides,
    }


def _request(**overrides):
    return {
        "request_id": "request_1",
        "user_email": "user@example.org",
        "password_hash": "hash",
        "user_name": "Name",
        "user_surname": "Surname",
        "user_role": 2,
        "request_status": "NEW",
        "creation_date": "2026-12-17T10:00:00Z",
        **overrides,
    }


def _add(database, entry):
    with database.transaction() as session:
        session.add(entry)


@pytest.mark.parametrize(
    "model, data, key",
    [
        (UserEntry, _user(last_login="2026-12-17T11:00:00Z"), "user_1"),
        (UserRequestEntry, _request(), "request_1"),
    ],
)
def test_entry_round_trip(database, model, data, key):
    _add(database, model.from_dict(data))

    with database.transaction() as session:
        assert session.get(model, key).to_dict() == data


@pytest.mark.parametrize(
    "model, data, key, prefix",
    [
        (UserEntry, _user(user_id=None), "user_id", "user_"),
        (UserRequestEntry, _request(request_id=None), "request_id", "request_"),
    ],
)
def test_id_is_generated_unless_given(model, data, key, prefix):
    assert getattr(model.from_dict(data), key).startswith(prefix)
    assert getattr(model.from_dict({**data, key: "given"}), key) == "given"


def test_user_email_names_one_account(database):
    _add(database, UserEntry.from_dict(_user()))

    with pytest.raises(
        FedbiomedError, match="FB634.*UNIQUE constraint failed: Users.user_email"
    ):
        _add(database, UserEntry.from_dict(_user(user_id="user_2")))


def test_same_email_can_request_again(database):
    """A new request is accepted for an email whose request was rejected."""
    _add(database, UserRequestEntry.from_dict(_request(request_status="REJECTED")))
    _add(database, UserRequestEntry.from_dict(_request(request_id="request_2")))


@pytest.mark.parametrize(
    "model, data",
    [
        (UserEntry, _user(user_role=3)),
        (UserRequestEntry, _request(user_role=3)),
        (UserRequestEntry, _request(request_status="APPROVED")),
    ],
)
def test_enum_columns_accept_only_their_enum_values(database, model, data):
    with pytest.raises(FedbiomedError, match="FB634.*CHECK constraint failed"):
        _add(database, model.from_dict(data))


@pytest.mark.parametrize(
    "model, data",
    [
        (UserEntry, _user(password_hash="secret-hash")),
        (UserRequestEntry, _request(password_hash="secret-hash")),
    ],
)
def test_password_hash_is_not_logged(database, security_events, model, data):
    _add(database, model.from_dict(data))

    assert "password_hash=<redacted>" in security_events[0]["db_args"]
    assert "secret-hash" not in security_events[0]["db_args"]


def test_users_log_writes_only(database, security_events):
    """Reading users, done for each admin request, leaves no security event."""
    _add(database, UserEntry.from_dict(_user()))
    with database.transaction() as session:
        session.scalars(select(UserEntry)).all()

    assert [event["operation"] for event in security_events] == ["insert"]


def test_requests_log_reads_and_writes(database, security_events):
    _add(database, UserRequestEntry.from_dict(_request()))
    with database.transaction() as session:
        session.scalars(select(UserRequestEntry)).all()

    assert [event["operation"] for event in security_events] == ["insert", "select"]
