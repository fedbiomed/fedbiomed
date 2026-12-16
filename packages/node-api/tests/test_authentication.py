# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

from datetime import timedelta

import pytest
from flask_jwt_extended import decode_token

LOGIN = "/api/auth/token/login"
REFRESH = "/api/auth/token/refresh"
REGISTER = "/api/auth/register"


def test_login_returns_tokens(app, client, normal_user):
    result = client.post(
        LOGIN, json={"email": normal_user["user_email"], "password": "TestPass123"}
    )
    assert result.status_code == 200
    tokens = result.json["result"]
    with app.app_context():
        access = decode_token(tokens["access_token"])
        refresh = decode_token(tokens["refresh_token"])
    assert access["sub"] == refresh["sub"] == normal_user["user_id"]
    assert access["type"] == "access"
    assert refresh["type"] == "refresh"
    assert access["role"] == normal_user["user_role"]


def test_token_auth_returns_identity(client, normal_user, user_headers):
    response = client.get("/api/token/auth", headers=user_headers)

    assert response.status_code == 200
    assert response.json["result"]["sub"] == normal_user["user_id"]


@pytest.mark.parametrize(
    "body,status",
    [({}, 400), ({"email": "unknown@example.org", "password": "TestPass123"}, 401)],
)
def test_login_invalid_request(client, body, status):
    assert client.post(LOGIN, json=body).status_code == status


def test_refresh_returns_new_tokens(app, client, normal_user, headers_for):
    headers = headers_for(normal_user, refresh=True)
    response = client.get(REFRESH, headers=headers)

    assert response.status_code == 200
    with app.app_context():
        new_access = decode_token(response.json["result"]["access_token"])
        new_refresh = decode_token(response.json["result"]["refresh_token"])
        previous_refresh = decode_token(headers["Authorization"].split()[1])
    assert new_access["sub"] == new_refresh["sub"] == normal_user["user_id"]
    assert new_access["type"] == "access"
    assert new_refresh["type"] == "refresh"
    assert new_refresh["jti"] != previous_refresh["jti"]
    assert new_access["fresh"] is False


def test_refresh_rejects_access_token(client, user_headers):
    response = client.get(REFRESH, headers=user_headers)
    assert response.status_code == 422
    assert response.json["msg"] == "Only refresh tokens are allowed"


def test_protected_route_rejects_refresh_token(client, normal_user, headers_for):
    response = client.get(
        "/api/config/node-id", headers=headers_for(normal_user, refresh=True)
    )
    assert response.status_code == 401
    assert response.json["success"] is False


def test_expired_token(client, normal_user, headers_for):
    headers = headers_for(normal_user, expires_delta=timedelta(seconds=-5))
    response = client.get("/api/config/node-id", headers=headers)
    assert response.status_code == 401
    assert response.json["success"] is False


@pytest.mark.parametrize("token", ["invalid", "a.b.c"])
def test_invalid_token(client, token):
    assert (
        client.get(
            "/api/config/node-id", headers={"Authorization": f"Bearer {token}"}
        ).status_code
        == 401
    )


def test_register_returns_request_id(client, registration_form):
    response = client.post(REGISTER, json=registration_form)

    assert response.status_code == 201
    assert response.json["success"] is True
    assert response.json["result"]["request_id"]


@pytest.mark.parametrize(
    "updates",
    [
        {"email": "bad-email"},
        {"password": "weak", "confirm": "weak"},
        {"confirm": "Different123"},
    ],
)
def test_registration_validation(client, registration_form, updates):
    registration_form.update(updates)
    assert client.post(REGISTER, json=registration_form).status_code == 400


def test_register_duplicate_email(client, normal_user, registration_form):
    registration_form["email"] = normal_user["user_email"]
    assert client.post(REGISTER, json=registration_form).status_code == 409


@pytest.mark.parametrize("old_password,status", [("wrong", 400), ("TestPass123", 200)])
def test_update_password(client, normal_user, user_headers, old_password, status):
    response = client.post(
        "/api/update-password",
        json={
            "email": normal_user["user_email"],
            "password": "Changed123",
            "old_password": old_password,
        },
        headers=user_headers,
    )

    assert response.status_code == status
    assert response.json["success"] is (status == 200)
