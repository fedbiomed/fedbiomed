# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

import pytest
from fedbiomed_node_api.constants import UserRequestStatus, UserRoleType
from fedbiomed_node_api.helpers.auth_helpers import set_password_hash


@pytest.fixture
def pending_request(services, registration_form):
    """Seed a new registration request for an admin route test."""
    record = {
        "request_id": "request_test",
        "request_status": UserRequestStatus.NEW,
        "user_email": registration_form["email"],
        "user_name": registration_form["name"],
        "user_surname": registration_form["surname"],
        "user_role": UserRoleType.USER,
        "password_hash": set_password_hash(registration_form["password"]),
    }
    services["user_database"].table("Requests").insert(record)
    return record


def test_admin_creates_user(client, admin_headers, registration_form):
    response = client.post(
        "/api/admin/users/create", json=registration_form, headers=admin_headers
    )

    assert response.status_code == 201
    assert response.json["success"] is True
    user = response.json["result"]
    assert user["user_id"]
    assert user["user_email"] == registration_form["email"]
    assert user["user_name"] == registration_form["name"]
    assert user["user_surname"] == registration_form["surname"]
    assert user["user_role"] == UserRoleType.USER


def test_admin_cannot_create_duplicate_user(
    client, admin_headers, normal_user, registration_form
):
    registration_form["email"] = normal_user["user_email"]
    response = client.post(
        "/api/admin/users/create", json=registration_form, headers=admin_headers
    )

    assert response.status_code == 409
    assert response.json == {
        "success": False,
        "result": None,
        "message": "Email already present.",
    }


def test_admin_removes_user(client, admin_headers, normal_user):
    user_id = normal_user["user_id"]
    response = client.delete(
        "/api/admin/users/remove", json={"user_id": user_id}, headers=admin_headers
    )

    assert response.status_code == 200
    assert response.json["success"] is True
    assert response.json["result"] == {"user_id": user_id}


@pytest.mark.parametrize(
    "method,path,extra",
    [
        ("DELETE", "remove", {}),
        ("PATCH", "change-role", {"role": UserRoleType.USER}),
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
    assert response.json["success"] is False
    assert response.json["result"] is None


def test_admin_changes_role(client, admin_headers, normal_user):
    response = client.patch(
        "/api/admin/users/change-role",
        json={"user_id": normal_user["user_id"], "role": UserRoleType.ADMIN},
        headers=admin_headers,
    )

    assert response.status_code == 200
    assert response.json["success"] is True
    assert response.json["result"] == {
        "role": UserRoleType.ADMIN,
        "email": normal_user["user_email"],
    }


def test_admin_resets_password(client, admin_headers, normal_user):
    response = client.patch(
        "/api/admin/users/reset-password",
        json={"user_id": normal_user["user_id"]},
        headers=admin_headers,
    )

    assert response.status_code == 200
    assert response.json["success"] is True
    result = response.json["result"]
    assert result["email"] == normal_user["user_email"]
    assert isinstance(result["password"], str)
    assert result["password"]


def test_admin_lists_registration_requests(client, admin_headers, pending_request):
    response = client.get("/api/admin/requests/list", headers=admin_headers)

    assert response.status_code == 200
    assert response.json["success"] is True
    [request] = response.json["result"]
    assert request["request_id"] == pending_request["request_id"]
    assert request["user_email"] == pending_request["user_email"]
    assert request["request_status"] == UserRequestStatus.NEW


def test_admin_approves_registration_request(client, admin_headers, pending_request):
    response = client.post(
        "/api/admin/requests/approve",
        json={"request_id": pending_request["request_id"]},
        headers=admin_headers,
    )

    assert response.status_code == 201
    assert response.json["success"] is True
    user = response.json["result"]
    assert user["user_id"]
    assert user["user_email"] == pending_request["user_email"]


def test_admin_rejects_registration_request(client, admin_headers, pending_request):
    response = client.post(
        "/api/admin/requests/reject",
        json={"request_id": pending_request["request_id"]},
        headers=admin_headers,
    )

    assert response.status_code == 200
    assert response.json["success"] is True
    request = response.json["result"]
    assert request["request_id"] == pending_request["request_id"]
    assert request["request_status"] == UserRequestStatus.REJECTED


@pytest.mark.parametrize("action", ["approve", "reject"])
def test_unknown_registration_request(client, admin_headers, action):
    response = client.post(
        f"/api/admin/requests/{action}",
        json={"request_id": "missing"},
        headers=admin_headers,
    )

    assert response.status_code == 400
    assert response.json == {
        "success": False,
        "result": None,
        "message": "Request with id missing not found",
    }
