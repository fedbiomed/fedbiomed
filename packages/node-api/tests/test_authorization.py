import pytest
from fedbiomed.common.constants import UserRoleType
from tinydb import Query

ADMIN_ENDPOINTS = [
    ("GET", "/api/admin/users/list"),
    ("POST", "/api/admin/users/create"),
    ("DELETE", "/api/admin/users/remove"),
    ("PATCH", "/api/admin/users/reset-password"),
    ("PATCH", "/api/admin/users/change-role"),
    ("GET", "/api/admin/requests/list"),
    ("POST", "/api/admin/requests/approve"),
    ("POST", "/api/admin/requests/reject"),
    ("GET", "/api/admin/security/logs"),
    ("PATCH", "/api/node/config"),
    ("GET", "/api/certificates/status"),
    ("POST", "/api/certificates"),
    ("POST", "/api/certificates/inspect"),
    ("DELETE", "/api/certificates/test"),
    ("GET", "/api/certificates/export"),
    ("POST", "/api/certificates/generate"),
    ("POST", "/api/certificates/replace"),
    ("GET", "/api/certificates/connection"),
]


@pytest.mark.parametrize("method,path", ADMIN_ENDPOINTS)
def test_admin_endpoint_rejects_unauthenticated_and_regular_user(
    client, user_headers, method, path
):
    assert client.open(path, method=method, json={}).status_code == 401
    assert (
        client.open(path, method=method, json={}, headers=user_headers).status_code
        == 403
    )


def test_admin_allowed(client, admin_headers):
    assert client.get("/api/admin/users/list", headers=admin_headers).status_code == 200


def test_demoted_admin_cannot_reuse_old_token(client, users, admin_user, admin_headers):
    users.update(
        {"user_role": UserRoleType.USER}, Query().user_id == admin_user["user_id"]
    )
    assert client.get("/api/admin/users/list", headers=admin_headers).status_code == 403


def test_deleted_admin_cannot_reuse_token(client, users, admin_user, admin_headers):
    users.remove(Query().user_id == admin_user["user_id"])
    assert client.get("/api/admin/users/list", headers=admin_headers).status_code in (
        400,
        401,
        403,
    )


def test_foreign_node_token_rejected(app, client, tmp_path, monkeypatch):
    from fedbiomed.common.constants import NODE_DATA_FOLDER
    from fedbiomed.node.config import node_component
    from fedbiomed_node_api.application import create_app
    from flask_jwt_extended import create_access_token

    root = tmp_path / "other-node"
    node_component.initiate(str(root))
    monkeypatch.setenv("DATA_PATH", str(root / NODE_DATA_FOLDER))
    # Match the signing key so the assertion exercises node-specific issuer validation.
    other = create_app(root, {"TESTING": True, "SECRET_KEY": app.config["SECRET_KEY"]})
    assert other.config["ID"] != app.config["ID"]
    with other.app_context():
        token = create_access_token(identity="foreign-user")
    response = client.get(
        "/api/config/node-id", headers={"Authorization": f"Bearer {token}"}
    )
    assert response.status_code == 401
