# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

"""Exercise full Node API workflows through the real application and node state."""

import pytest
from fedbiomed.node.dataset_manager import DatasetManager
from fedbiomed_node_api.constants import UserRequestStatus


@pytest.fixture
def app(node_app_factory):
    return node_app_factory()


def test_api_dataset_crud_visible_to_core(
    app, client, user_headers, sample_csv, dataset_body
):
    manager = DatasetManager(app.config["NODE_DB_PATH"])
    created = client.post("/api/datasets/add", json=dataset_body, headers=user_headers)
    assert created.status_code == 200
    saved_dataset = created.json["result"]
    assert saved_dataset["name"] == dataset_body["name"]
    assert saved_dataset["tags"] == dataset_body["tags"]
    dataset_id = saved_dataset["dataset_id"]
    assert manager.get_dataset(dataset_id)["name"] == saved_dataset["name"]
    result = client.post(
        "/api/datasets/update",
        json={
            "dataset_id": dataset_id,
            "name": "Updated dataset",
            "desc": "Updated description",
            "tags": ["updated"],
        },
        headers=user_headers,
    )
    assert result.status_code == 200, result.json
    dataset = manager.get_dataset(dataset_id)
    assert dataset["name"] == "Updated dataset"
    assert dataset["description"] == "Updated description"
    assert dataset["tags"] == ["updated"]
    result = client.post(
        "/api/datasets/remove", json={"dataset_id": dataset_id}, headers=user_headers
    )
    assert result.status_code == 200
    assert not manager.get_dataset(dataset_id)
    assert sample_csv.is_file()


def test_config_conflict_preserves_all_sections(app, client, admin_headers):
    config = app.extensions["node_api_config"].node_config
    config.set("security", "minimum_samples", "8")
    config.write()
    original_name = config.get("default", "name")
    sections = {
        "default": {"values": {"name": "New node name"}},
        "security": {
            "values": {"minimum_samples": 9},
            "base_values": {"minimum_samples": 7},
        },
    }
    response = client.patch(
        "/api/node/config", json={"sections": sections}, headers=admin_headers
    )
    assert response.status_code == 409, response.json
    config.read()
    assert config.getint("security", "minimum_samples") == 8
    assert config.get("default", "name") == original_name
    response = client.patch(
        "/api/node/config",
        json={"sections": sections, "force": True},
        headers=admin_headers,
    )
    assert response.status_code == 200, response.json
    config.read()
    assert config.getint("security", "minimum_samples") == 9
    assert config.get("default", "name") == "New node name"


def test_password_change_updates_login(client, normal_user, users):
    email = normal_user["user_email"]
    login = "/api/auth/token/login"
    response = client.post(login, json={"email": email, "password": "TestPass123"})
    assert response.status_code == 200
    account = users.get(lambda user: user["user_id"] == normal_user["user_id"])
    assert account["last_login"]
    token = response.json["result"]["access_token"]
    updated = client.post(
        "/api/update-password",
        json={"email": email, "password": "Changed123", "old_password": "TestPass123"},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert updated.status_code == 200
    assert (
        client.post(login, json={"email": email, "password": "TestPass123"}).status_code
        == 401
    )
    assert (
        client.post(login, json={"email": email, "password": "Changed123"}).status_code
        == 200
    )


def test_admin_password_reset_updates_login(client, admin_headers, normal_user):
    reset = client.patch(
        "/api/admin/users/reset-password",
        json={"user_id": normal_user["user_id"]},
        headers=admin_headers,
    )
    assert reset.status_code == 200

    email = normal_user["user_email"]
    login = "/api/auth/token/login"
    old = client.post(login, json={"email": email, "password": "TestPass123"})
    assert old.status_code == 401
    new = client.post(
        login, json={"email": email, "password": reset.json["result"]["password"]}
    )
    assert new.status_code == 200


@pytest.mark.parametrize(
    "action,review_status,login_status", [("approve", 201, 200), ("reject", 200, 401)]
)
def test_registration_review_controls_login(
    client, admin_headers, registration_form, action, review_status, login_status
):
    registration = client.post("/api/auth/register", json=registration_form)
    assert registration.status_code == 201
    request_id = registration.json["result"]["request_id"]

    review = client.post(
        f"/api/admin/requests/{action}",
        json={"request_id": request_id},
        headers=admin_headers,
    )
    assert review.status_code == review_status

    listed = client.get("/api/admin/requests/list", headers=admin_headers)
    assert listed.status_code == 200
    pending = listed.json["result"]
    if action == "approve":
        assert pending == []
    else:
        [request] = pending
        assert request["request_id"] == request_id
        assert request["request_status"] == UserRequestStatus.REJECTED

    login = client.post(
        "/api/auth/token/login",
        json={key: registration_form[key] for key in ("email", "password")},
    )
    assert login.status_code == login_status
