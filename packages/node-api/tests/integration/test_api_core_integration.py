# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

from configparser import ConfigParser
from pathlib import Path

import pytest
from fedbiomed.node.config import NodeConfig
from fedbiomed.node.dataset_manager import DatasetManager


@pytest.fixture
def app(node_app_factory):
    return node_app_factory()


@pytest.fixture
def core_dataset(app, sample_csv):
    manager = DatasetManager(app.config["NODE_DB_PATH"])
    return manager.add_database(
        name="Sample",
        data_type="csv",
        tags=["sample"],
        description="API integration test",
        path=str(sample_csv),
    )


def test_api_lists_datasets_registered_by_core(client, user_headers, core_dataset):
    response = client.post("/api/datasets/list", json={}, headers=user_headers)

    assert response.status_code == 200
    assert [dataset["dataset_id"] for dataset in response.json["result"]] == [
        core_dataset
    ]


def test_csv_preview_reads_configured_data_directory(client, user_headers, sample_csv):
    response = client.post(
        "/api/datasets/get-csv-data",
        json={"path": [sample_csv.name]},
        headers=user_headers,
    )

    assert response.status_code == 200
    result = response.json["result"]
    assert result["columns"] == ["feature", "target"]
    assert result["data"] == [["1", "0"], ["2", "1"], ["3", "0"]]
    assert result["samples"] == 3


def test_core_removal_visible_to_api(app, client, user_headers, core_dataset):
    manager = DatasetManager(app.config["NODE_DB_PATH"])
    manager.delete_dataset_by_id(core_dataset, recursive=True)
    response = client.post("/api/datasets/list", json={}, headers=user_headers)
    assert response.status_code == 200
    assert response.json["result"] == []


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


def test_add_dataset_refuses_fewer_samples_than_the_node_minimum(
    client, user_headers, data_dir
):
    (data_dir / "small.csv").write_text("id,age\na,1\n")
    response = client.post(
        "/api/datasets/add",
        json={
            "name": "Small dataset",
            "type": "csv",
            "tags": ["small"],
            "desc": "Below the configured sample minimum",
            "path": ["small.csv"],
        },
        headers=user_headers,
    )

    assert response.status_code == 400
    assert "below the node's minimum required (2)" in response.json["message"]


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


def test_configuration_uses_component_data_and_db_paths(app, data_dir):
    assert Path(app.config["DATA_PATH_SAVE"]) == data_dir
    assert Path(app.config["NODE_DB_PATH"]).is_relative_to(
        Path(app.config["NODE_FEDBIOMED_ROOT"])
    )
    assert "DEFAULT_ADMIN_CREDENTIAL" not in app.config


def test_fresh_node_admin_can_sign_in(app, client):
    config = ConfigParser()
    config.read(Path(app.config["NODE_FEDBIOMED_ROOT"]) / "etc" / "config_gui.ini")
    credentials = config["init_admin"]
    response = client.post(
        "/api/auth/token/login",
        json={"email": credentials["email"], "password": credentials["password"]},
    )
    assert response.status_code == 200
    assert response.json["result"]["access_token"]


def test_node_apps_keep_services_local(app, node_app_factory):
    other = node_app_factory("other_node")
    first_services = app.extensions["node_api_services"]
    other_services = other.extensions["node_api_services"]

    first_users = first_services["user_database"].table("Users")
    first_users.insert({"user_email": "first-only@example.org"})
    first_services["repository_file_sizes"]["sample.csv"] = 12

    assert app.config["ID"] != other.config["ID"]
    assert len(first_users) == 2
    assert len(other_services["user_database"].table("Users")) == 1
    assert not other_services["repository_file_sizes"]
