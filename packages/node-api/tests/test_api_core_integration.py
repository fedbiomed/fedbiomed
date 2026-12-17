# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

from configparser import ConfigParser
from pathlib import Path

import pytest
from fedbiomed.common.db import get_database
from fedbiomed.node.config import NodeConfig
from fedbiomed.node.dataset_manager import DatasetManager
from fedbiomed.node.db_entries import NodeProcessStateEntry


@pytest.fixture
def app(node_app_factory):
    return node_app_factory()


def test_api_lists_datasets_registered_by_core(client, user_headers, core_dataset):
    response = client.post("/api/datasets/list", json={}, headers=user_headers)

    assert response.status_code == 200
    assert [dataset["dataset_id"] for dataset in response.json["result"]] == [
        core_dataset
    ]


def test_core_removal_visible_to_api(app, client, user_headers, core_dataset):
    manager = DatasetManager(app.config["NODE_DB_PATH"])
    manager.delete_dataset_by_id(core_dataset, recursive=True)
    response = client.post("/api/datasets/list", json={}, headers=user_headers)
    assert response.status_code == 200
    assert response.json["result"] == []


def test_medical_folder_mapping_saved_in_core(app, client, user_headers):
    mapping = {"T1": ["t1", "t1_weighted"]}
    response = client.post(
        "/api/datasets/medical-folder-dataset/add-dlp",
        json={"name": "MRI folders", "modalities_mapping": mapping},
        headers=user_headers,
    )

    assert response.status_code == 200
    manager = DatasetManager(app.config["NODE_DB_PATH"])
    plan, blocks = manager.get_dlp_by_id(response.json["result"])
    assert plan["dlp_name"] == "MRI folders"
    assert plan["target_dataset_type"] == "medical-folder"
    [block] = blocks
    assert block["map"] == mapping


def test_config_write_visible_to_core(app, client, admin_headers):
    response = client.patch(
        "/api/node/config",
        json={"sections": {"security": {"values": {"minimum_samples": 7}}}},
        headers=admin_headers,
    )
    assert response.status_code == 200, response.json
    cfg = NodeConfig(root=app.config["NODE_FEDBIOMED_ROOT"])
    assert cfg.getint("security", "minimum_samples") == 7


def test_core_config_write_visible_to_api(app, client, admin_headers):
    cfg = NodeConfig(root=app.config["NODE_FEDBIOMED_ROOT"])
    cfg.set("default", "name", "Updated from core")
    cfg.write()

    response = client.get("/api/node/config", headers=admin_headers)

    assert response.status_code == 200, response.json
    fields = response.json["result"]["sections"]["default"]["fields"]
    assert fields["name"]["value"] == "Updated from core"


@pytest.mark.parametrize("endpoint", ["export", "status"])
def test_certificate_endpoints_only_return_public_certificate(
    app, client, admin_headers, endpoint
):
    cfg = app.extensions["node_api_config"].node_config
    public_path = Path(cfg.getpath("certificate", "public_key"))
    response = client.get(f"/api/certificates/{endpoint}", headers=admin_headers)

    assert response.status_code == 200
    assert "PRIVATE KEY" not in response.get_data(as_text=True)
    result = response.json["result"]
    if endpoint == "export":
        assert result == {
            "component_id": app.config["ID"],
            "filename": public_path.name,
            "certificate": public_path.read_text(),
        }
    else:
        assert result["certificate"]["certificate"] == public_path.read_text()
        assert result["certificate"]["fingerprint"]


def test_inspect_own_public_certificate(app, client, admin_headers):
    cfg = app.extensions["node_api_config"].node_config
    public = Path(cfg.getpath("certificate", "public_key")).read_text()
    result = client.post(
        "/api/certificates/inspect",
        json={"certificate": public},
        headers=admin_headers,
    )
    assert result.status_code == 200, result.json
    assert result.json["result"]["fingerprint"]


def test_process_state_serialization(app, client, user_headers):
    database = get_database(app.config["NODE_DB_PATH"])
    with database.transaction() as session:
        session.add(
            NodeProcessStateEntry(
                node_id=app.config["ID"],
                node_name="Test node",
                state="stopped",
                action="stop",
                pid=123,
            )
        )

    response = client.get("/api/node/process-state", headers=user_headers)

    assert response.status_code == 200
    state = response.json["result"]
    assert state["state"] == "stopped"
    assert state["pid"] == 123
    assert state["config_modified_after_startup"] is False


def test_process_state_before_first_start(app, client, user_headers):
    response = client.get("/api/node/process-state", headers=user_headers)

    assert response.status_code == 200
    state = response.json["result"]
    assert state["node_id"] == app.config["ID"]
    assert state["state"] == "unknown"
    assert "pid" not in state
    assert state["config_modified_after_startup"] is False


def test_configuration_uses_component_data_and_db_paths(app, data_dir):
    assert Path(app.config["DATA_PATH_SAVE"]) == data_dir
    assert Path(app.config["NODE_DB_PATH"]).is_relative_to(
        Path(app.config["NODE_FEDBIOMED_ROOT"])
    )
    assert "DEFAULT_ADMIN_CREDENTIAL" not in app.config


@pytest.mark.parametrize("correct_password,status", [(True, 200), (False, 401)])
def test_fresh_node_admin_can_sign_in(app, client, correct_password, status):
    config = ConfigParser()
    config.read(Path(app.config["NODE_FEDBIOMED_ROOT"]) / "etc" / "config_gui.ini")
    credentials = config["init_admin"]
    response = client.post(
        "/api/auth/token/login",
        json={
            "email": credentials["email"],
            "password": credentials["password"] if correct_password else "incorrect",
        },
    )
    assert response.status_code == status
    if correct_password:
        assert response.json["result"]["access_token"]
    else:
        assert response.json["success"] is False


def test_node_apps_keep_services_local(app, node_app_factory):
    other = node_app_factory("other_node")
    first_services = app.extensions["node_api_services"]
    other_services = other.extensions["node_api_services"]

    first_users = first_services["user_manager"]
    first_users.add_user("first-only@example.org", "Test1234", "First", "Only")
    first_services["repository_file_sizes"]["sample.csv"] = 12

    assert app.config["ID"] != other.config["ID"]
    assert len(first_users.list_users()) == 2
    assert len(other_services["user_manager"].list_users()) == 1
    assert not other_services["repository_file_sizes"]
