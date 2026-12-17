# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

import pytest
from fedbiomed_node_api.constants import UserRoleType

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
@pytest.mark.parametrize("authenticated,status", [(False, 401), (True, 403)])
def test_admin_endpoint_requires_admin(
    client, user_headers, method, path, authenticated, status
):
    response = client.open(
        path, method=method, json={}, headers=user_headers if authenticated else {}
    )
    assert response.status_code == status
    assert response.json["success"] is False


def test_admin_allowed(client, admin_headers, admin_user):
    response = client.get("/api/admin/users/list", headers=admin_headers)
    assert response.status_code == 200
    assert [user["user_id"] for user in response.json["result"]] == [
        admin_user["user_id"]
    ]


def test_demoted_admin_cannot_reuse_old_token(client, users, admin_user, admin_headers):
    users.update(
        {"user_role": UserRoleType.USER},
        lambda user: user["user_id"] == admin_user["user_id"],
    )
    assert client.get("/api/admin/users/list", headers=admin_headers).status_code == 403


def test_deleted_admin_cannot_reuse_token(client, users, admin_user, admin_headers):
    users.remove(lambda user: user["user_id"] == admin_user["user_id"])
    response = client.get("/api/admin/users/list", headers=admin_headers)
    assert response.status_code == 400
    assert (
        response.json["message"]
        == "Can not check user role. Please contact system provider"
    )


def test_foreign_node_token_rejected(client, app_factory, headers_for, normal_user):
    other = app_factory("other_node")
    response = client.get(
        "/api/config/node-id", headers=headers_for(normal_user, target_app=other)
    )
    assert response.status_code == 401
    assert response.json["success"] is False
