import pytest


def test_repository_lists_visible_files_and_folders(
    client, user_headers, data_dir, saved_dataset
):
    (data_dir / ".hidden").write_text("hidden")
    (data_dir / "folder").mkdir()
    response = client.post("/api/repository/list", json={}, headers=user_headers)
    assert response.status_code == 200
    entries = {item["name"]: item for item in response.json["result"]["files"]}
    assert ".hidden" not in entries
    assert entries["folder"]["type"] == "dir"
    assert (
        entries["sample.csv"]["registered"]["dataset_id"] == saved_dataset["dataset_id"]
    )
    assert entries["sample.csv"]["path"] == ["sample.csv"]


def test_repository_nested_path(client, user_headers, data_dir):
    (data_dir / "folder").mkdir()
    (data_dir / "folder" / "file.txt").write_text("sample")
    response = client.post(
        "/api/repository/list", json={"path": ["folder"]}, headers=user_headers
    )
    assert response.status_code == 200
    assert response.json["result"]["files"][0]["path"] == ["folder", "file.txt"]


def test_repository_listing_cap(client, user_headers, data_dir, mocker):
    for i in range(1001):
        (data_dir / f"item-{i}").touch()
    mocker.patch(
        "fedbiomed_node_api.routes.repository.file_stats", return_value=(None, "0.0 B")
    )
    response = client.post("/api/repository/list", json={}, headers=user_headers)
    assert response.status_code == 200
    assert len(response.json["result"]["files"]) <= 1000
    assert response.json["result"]["displays"] == 1000


@pytest.mark.parametrize("body", [{"path": "folder"}, {"refresh": "yes"}])
def test_repository_invalid_schema(client, user_headers, body):
    assert (
        client.post("/api/repository/list", json=body, headers=user_headers).status_code
        == 400
    )
