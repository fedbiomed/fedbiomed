import pytest
from fedbiomed.common.constants import UserRequestStatus, UserRoleType
from tinydb import Query


def form(email="new@example.org"):
    return {
        "email": email,
        "name": "New",
        "surname": "User",
        "password": "Strong123",
        "confirm": "Strong123",
    }


def test_admin_creates_and_removes_user(client, admin_headers, users):
    response = client.post(
        "/api/admin/users/create", json=form(), headers=admin_headers
    )
    assert response.status_code == 201
    user_id = response.json["result"]["user_id"]
    assert users.get(Query().user_id == user_id)["user_role"] == UserRoleType.USER
    assert (
        client.post(
            "/api/admin/users/create", json=form(), headers=admin_headers
        ).status_code
        == 409
    )
    assert (
        client.delete(
            "/api/admin/users/remove", json={"user_id": user_id}, headers=admin_headers
        ).status_code
        == 200
    )
    assert users.get(Query().user_id == user_id) is None


@pytest.mark.parametrize(
    "method,path,extra",
    [
        ("DELETE", "remove", {}),
        ("PATCH", "change-role", {"role": 2}),
        ("PATCH", "reset-password", {}),
    ],
)
def test_admin_cannot_modify_own_account(
    client, admin_headers, admin_user, method, path, extra
):
    response = client.open(
        f"/api/admin/users/{path}",
        method=method,
        json={"user_id": admin_user["user_id"], **extra},
        headers=admin_headers,
    )
    assert response.status_code == 400


def test_admin_changes_role(client, admin_headers, normal_user, users):
    response = client.patch(
        "/api/admin/users/change-role",
        json={"user_id": normal_user["user_id"], "role": 1},
        headers=admin_headers,
    )
    assert response.status_code == 200
    assert (
        users.get(Query().user_id == normal_user["user_id"])["user_role"]
        == UserRoleType.ADMIN
    )


def test_admin_resets_password(client, admin_headers, normal_user):
    response = client.patch(
        "/api/admin/users/reset-password",
        json={"user_id": normal_user["user_id"]},
        headers=admin_headers,
    )
    assert response.status_code == 200
    email = normal_user["user_email"]
    assert (
        client.post(
            "/api/auth/token/login",
            json={"email": email, "password": response.json["result"]["password"]},
        ).status_code
        == 200
    )
    assert (
        client.post(
            "/api/auth/token/login", json={"email": email, "password": "TestPass123"}
        ).status_code
        == 401
    )


@pytest.mark.parametrize("action,status", [("approve", 201), ("reject", 200)])
def test_registration_request_lifecycle(
    client, admin_headers, services, users, action, status
):
    created = client.post("/api/auth/register", json=form())
    assert created.status_code == 201
    request_id = created.json["result"]["request_id"]
    requests = services["user_database"].table("Requests")
    assert requests.get(Query().request_id == request_id) is not None
    assert (
        client.get("/api/admin/requests/list", headers=admin_headers).status_code == 200
    )
    response = client.post(
        f"/api/admin/requests/{action}",
        json={"request_id": request_id},
        headers=admin_headers,
    )
    assert response.status_code == status
    user = users.get(Query().user_email == form()["email"])
    if action == "approve":
        assert user is not None
        assert requests.get(Query().request_id == request_id) is None
    else:
        assert user is None
        assert (
            requests.get(Query().request_id == request_id)["request_status"]
            == UserRequestStatus.REJECTED
        )


@pytest.mark.parametrize("action", ["approve", "reject"])
def test_unknown_registration_request(client, admin_headers, action):
    assert (
        client.post(
            f"/api/admin/requests/{action}",
            json={"request_id": "missing"},
            headers=admin_headers,
        ).status_code
        == 400
    )
