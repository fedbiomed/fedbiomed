# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

"""Repository integration tests using the node's actual data directory."""

import pytest


@pytest.fixture
def app(node_app_factory):
    return node_app_factory()


def test_repository_lists_visible_files_and_folders(
    client, user_headers, data_dir, core_dataset
):
    (data_dir / ".hidden").touch()
    (data_dir / "folder").mkdir()

    response = client.post("/api/repository/list", json={}, headers=user_headers)

    assert response.status_code == 200
    entries = {item["name"]: item for item in response.json["result"]["files"]}
    assert set(entries) == {"folder", "sample.csv"}
    assert entries["folder"]["type"] == "dir"
    assert entries["sample.csv"]["type"] == "file"
    assert entries["sample.csv"]["registered"]["dataset_id"] == core_dataset
    assert entries["sample.csv"]["path"] == ["sample.csv"]


def test_repository_nested_path(client, user_headers, data_dir):
    (data_dir / "root.txt").touch()
    folder = data_dir / "folder"
    folder.mkdir()
    (folder / "file.txt").touch()

    response = client.post(
        "/api/repository/list", json={"path": ["folder"]}, headers=user_headers
    )

    assert response.status_code == 200
    [entry] = response.json["result"]["files"]
    assert entry["path"] == ["folder", "file.txt"]


def test_repository_listing_cap(client, user_headers, data_dir):
    names = {f"item-{i}" for i in range(1001)}
    for name in names:
        (data_dir / name).touch()

    response = client.post("/api/repository/list", json={}, headers=user_headers)

    assert response.status_code == 200
    result = response.json["result"]
    assert result["number"] == 1001
    assert result["displays"] == len(result["files"]) == 1000
    displayed = {entry["name"] for entry in result["files"]}
    assert len(displayed) == 1000
    assert displayed < names


@pytest.mark.parametrize("body", [{"path": "folder"}, {"refresh": "yes"}])
def test_repository_invalid_schema(client, user_headers, body):
    response = client.post("/api/repository/list", json=body, headers=user_headers)
    assert response.status_code == 400
    assert response.json["success"] is False
