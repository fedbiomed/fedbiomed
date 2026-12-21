import pytest
from fedbiomed.common.db import get_database
from fedbiomed.common.exceptions import FedbiomedError
from fedbiomed_node_api.db_entries import UserEntry, UserRequestEntry
from fedbiomed_node_api.user_manager import UserManager


@pytest.fixture
def manager(tmp_path):
    return UserManager(str(tmp_path / "node.sqlite"))


@pytest.fixture
def user(manager):
    return manager.add_user("user@example.org", "Pass1234", "Name", "Surname")


@pytest.fixture
def user_request(manager):
    return manager.add_request("new@example.org", "Pass1234", "New", "User")


def test_default_admin_is_added_once(manager):
    manager.add_default_admin("admin@example.org", "Admin123")
    manager.add_default_admin("other@example.org", "Other123")

    [admin] = manager.list_users()
    assert admin["user_email"] == "admin@example.org"
    assert admin["user_role"] == UserEntry.Role.ADMIN.value
    assert manager.check_password("admin@example.org", "Admin123")


def test_added_user_has_user_role_and_dates(manager, user):
    assert user["user_id"].startswith("user_")
    assert user["user_role"] == UserEntry.Role.USER.value
    assert user["creation_date"].endswith("Z")
    assert manager.get_user(user["user_id"]) == user


def test_password_hash_is_never_returned(manager, user, user_request):
    """Rows given to the routes leave out the password hash."""
    rows = [
        user,
        user_request,
        manager.get_user(user["user_id"]),
        manager.get_user_by_email(user["user_email"]),
        manager.check_password(user["user_email"], "Pass1234"),
        manager.set_password(user["user_id"], "New12345"),
        manager.set_role(user["user_id"], UserEntry.Role.ADMIN.value),
        manager.get_request(user_request["request_id"]),
        manager.reject_request(user_request["request_id"]),
        *manager.list_users(),
        *manager.list_requests(),
    ]

    assert all("password_hash" not in row for row in rows)


def test_passwords_are_stored_hashed(tmp_path):
    """Accounts and requests never store the password itself."""
    db_path = str(tmp_path / "node.sqlite")
    manager = UserManager(db_path)
    user = manager.add_user("user@example.org", "Pass1234", "Name", "Surname")
    request = manager.add_request("new@example.org", "Pass1234", "New", "User")

    with get_database(db_path).transaction() as session:
        assert session.get(UserEntry, user["user_id"]).password_hash != "Pass1234"
        assert (
            session.get(UserRequestEntry, request["request_id"]).password_hash
            != "Pass1234"
        )


@pytest.mark.parametrize(
    "email, password, matches",
    [
        ("user@example.org", "Pass1234", True),
        ("user@example.org", "Wrong123", False),
        ("missing@example.org", "Pass1234", False),
    ],
    ids=["right", "wrong password", "unknown email"],
)
def test_check_password(manager, user, email, password, matches):
    assert (manager.check_password(email, password) == user) is matches


def test_set_password_replaces_the_password(manager, user):
    manager.set_password(user["user_id"], "New12345")

    assert manager.check_password(user["user_email"], "New12345")
    assert not manager.check_password(user["user_email"], "Pass1234")


def test_set_role(manager, user):
    changed = manager.set_role(user["user_id"], UserEntry.Role.ADMIN.value)

    assert changed["user_role"] == UserEntry.Role.ADMIN.value
    assert manager.get_user(user["user_id"])["user_role"] == UserEntry.Role.ADMIN.value


def test_record_login(manager, user):
    manager.record_login(user["user_id"])

    assert manager.get_user(user["user_id"])["last_login"].endswith("Z")


def test_remove_user(manager, user):
    assert manager.remove_user(user["user_id"]) == user
    assert manager.get_user(user["user_id"]) is None


@pytest.mark.parametrize(
    "call",
    [
        lambda manager: manager.get_user("missing"),
        lambda manager: manager.get_user_by_email("missing@example.org"),
        lambda manager: manager.remove_user("missing"),
        lambda manager: manager.set_password("missing", "New12345"),
        lambda manager: manager.set_role("missing", UserEntry.Role.ADMIN.value),
        lambda manager: manager.get_request("missing"),
        lambda manager: manager.approve_request("missing"),
        lambda manager: manager.reject_request("missing"),
    ],
)
def test_missing_row_gives_none(manager, call):
    assert call(manager) is None


def test_login_of_missing_user_changes_nothing(manager):
    manager.record_login("missing")

    assert manager.list_users() == []


def test_email_names_one_account(manager, user):
    with pytest.raises(FedbiomedError, match="FB634.*UNIQUE"):
        manager.add_user(user["user_email"], "Other123", "Other", "User")


def test_added_request_is_new(manager, user_request):
    assert user_request["request_id"].startswith("request_")
    assert user_request["request_status"] == UserRequestEntry.Status.NEW.value
    assert user_request["user_role"] == UserEntry.Role.USER.value
    assert manager.list_requests() == [user_request]


def test_approval_turns_the_request_into_an_account(manager, user_request):
    """The account keeps the request's password; the request is removed."""
    user = manager.approve_request(user_request["request_id"])

    assert user["user_email"] == user_request["user_email"]
    assert user["user_role"] == user_request["user_role"]
    assert manager.check_password(user_request["user_email"], "Pass1234") == user
    assert manager.list_requests() == []


def test_approval_of_email_with_account_changes_nothing(manager, user_request):
    """Refused by the unique email, the request stays and no account is added."""
    manager.add_user(user_request["user_email"], "Other123", "Other", "User")

    with pytest.raises(FedbiomedError, match="FB634.*UNIQUE"):
        manager.approve_request(user_request["request_id"])

    assert manager.list_requests() == [user_request]
    assert len(manager.list_users()) == 1


def test_reject_request(manager, user_request):
    rejected = manager.reject_request(user_request["request_id"])

    assert rejected["request_status"] == UserRequestEntry.Status.REJECTED.value
    assert manager.list_requests() == [rejected]
