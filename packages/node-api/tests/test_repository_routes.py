import os

import pytest
from fedbiomed_node_api.routes import repository


@pytest.fixture
def repository_files(mocker):
    """Supply directory entries and metadata without creating files."""
    filesystem = mocker.patch.object(repository, "os", wraps=os)
    filesystem.sep = os.sep
    filesystem.path = mocker.Mock(wraps=os.path)
    filesystem.path.exists.return_value = True
    filesystem.path.isdir.return_value = True
    filesystem.path.isfile.return_value = True
    mocker.patch.object(repository, "file_stats", return_value=(None, "0.0 B"))
    return filesystem


def test_repository_lists_visible_files_and_folders(
    client, user_headers, dataset_record, dataset_manager, repository_files
):
    repository_files.listdir.return_value = [".hidden", "folder", "sample.csv"]
    repository_files.path.isfile.side_effect = (
        lambda path: os.path.basename(path) == "sample.csv"
    )
    dataset_manager.list_my_datasets.return_value = [dataset_record]
    response = client.post("/api/repository/list", json={}, headers=user_headers)

    assert response.status_code == 200
    entries = {item["name"]: item for item in response.json["result"]["files"]}
    assert set(entries) == {"folder", "sample.csv"}
    assert entries["folder"]["type"] == "dir"
    assert (
        entries["sample.csv"]["registered"]["dataset_id"]
        == dataset_record["dataset_id"]
    )
    assert entries["sample.csv"]["path"] == ["sample.csv"]


def test_repository_nested_path(client, user_headers, repository_files):
    repository_files.listdir.return_value = ["file.txt"]
    response = client.post(
        "/api/repository/list", json={"path": ["folder"]}, headers=user_headers
    )
    assert response.status_code == 200
    assert response.json["result"]["files"][0]["path"] == ["folder", "file.txt"]


def test_repository_listing_cap(client, user_headers, repository_files):
    repository_files.listdir.return_value = [f"item-{i}" for i in range(1001)]

    response = client.post("/api/repository/list", json={}, headers=user_headers)

    assert response.status_code == 200
    result = response.json["result"]
    assert result["number"] == 1001
    assert result["displays"] == len(result["files"]) == 1000


@pytest.mark.parametrize("body", [{"path": "folder"}, {"refresh": "yes"}])
def test_repository_invalid_schema(client, user_headers, body):
    assert (
        client.post("/api/repository/list", json=body, headers=user_headers).status_code
        == 400
    )
