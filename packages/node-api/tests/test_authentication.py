from datetime import timedelta

import pytest
from flask_jwt_extended import create_access_token, decode_token
from tinydb import Query

LOGIN = "/api/auth/token/login"
REFRESH = "/api/auth/token/refresh"
REGISTER = "/api/auth/register"


def test_login_tokens_and_last_login(app, client, normal_user, users):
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
    assert users.get(Query().user_id == normal_user["user_id"])["last_login"]
    assert (
        client.get(
            "/api/token/auth",
            headers={"Authorization": "Bearer " + tokens["access_token"]},
        ).json["result"]["sub"]
        == normal_user["user_id"]
    )


@pytest.mark.parametrize(
    "body,status",
    [({}, 400), ({"email": "unknown@example.org", "password": "TestPass123"}, 401)],
)
def test_login_invalid_request(client, body, status):
    assert client.post(LOGIN, json=body).status_code == status


def test_refresh_and_token_type_checks(app, client, normal_user):
    login = client.post(
        LOGIN, json={"email": normal_user["user_email"], "password": "TestPass123"}
    )
    tokens = login.json["result"]
    access = {"Authorization": "Bearer " + tokens["access_token"]}
    refresh = {"Authorization": "Bearer " + tokens["refresh_token"]}
    assert client.get(REFRESH, headers=access).status_code in (401, 422)
    assert client.get("/api/config/node-id", headers=refresh).status_code == 401
    response = client.get(REFRESH, headers=refresh)
    assert response.status_code == 200
    with app.app_context():
        new_access = decode_token(response.json["result"]["access_token"])
        new_refresh = decode_token(response.json["result"]["refresh_token"])
        assert new_access["jti"] != decode_token(tokens["access_token"])["jti"]
    assert new_access["sub"] == new_refresh["sub"] == normal_user["user_id"]
    assert new_access["fresh"] is False


def test_expired_token(app, client):
    with app.app_context():
        token = create_access_token(
            identity="test", expires_delta=timedelta(seconds=-5)
        )
    assert (
        client.get(
            "/api/config/node-id", headers={"Authorization": f"Bearer {token}"}
        ).status_code
        == 401
    )


@pytest.mark.parametrize("token", ["invalid", "a.b.c"])
def test_invalid_token(client, token):
    assert (
        client.get(
            "/api/config/node-id", headers={"Authorization": f"Bearer {token}"}
        ).status_code
        == 401
    )


@pytest.mark.parametrize(
    "updates,status",
    [
        ({"email": "bad-email"}, 400),
        ({"password": "weak", "confirm": "weak"}, 400),
        ({"confirm": "Different123"}, 400),
    ],
)
def test_registration_validation(client, updates, status):
    body = {
        "email": "new@example.org",
        "password": "Strong123",
        "confirm": "Strong123",
        "name": "New",
        "surname": "User",
    }
    assert client.post(REGISTER, json={**body, **updates}).status_code == status


def test_register_duplicate_email(client, normal_user):
    body = {
        "email": normal_user["user_email"],
        "password": "Strong123",
        "confirm": "Strong123",
        "name": "New",
        "surname": "User",
    }
    assert client.post(REGISTER, json=body).status_code == 409


def test_update_password(client, normal_user, user_headers):
    email = normal_user["user_email"]
    body = {"email": email, "password": "Changed123", "old_password": "wrong"}
    assert (
        client.post("/api/update-password", json=body, headers=user_headers).status_code
        == 400
    )
    body["old_password"] = "TestPass123"
    assert (
        client.post("/api/update-password", json=body, headers=user_headers).status_code
        == 200
    )
    assert (
        client.post(LOGIN, json={"email": email, "password": "TestPass123"}).status_code
        == 401
    )
    assert (
        client.post(LOGIN, json={"email": email, "password": "Changed123"}).status_code
        == 200
    )
