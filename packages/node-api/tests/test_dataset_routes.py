# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

"""Dataset route integration tests against temporary CSV files and SQLite."""

import pytest
from fedbiomed.node.dataset_manager import DatasetManager


@pytest.fixture
def app(node_app_factory):
    return node_app_factory()


def test_add_dataset_returns_saved_metadata(
    app, client, user_headers, dataset_body, sample_csv
):
    response = client.post("/api/datasets/add", json=dataset_body, headers=user_headers)

    assert response.status_code == 200
    result = response.json["result"]
    saved = DatasetManager(app.config["NODE_DB_PATH"]).get_dataset(result["dataset_id"])
    assert saved is not None
    assert result["name"] == saved["name"] == dataset_body["name"]
    assert result["tags"] == saved["tags"] == dataset_body["tags"]
    assert result["description"] == saved["description"] == dataset_body["desc"]
    assert result["path"] == saved["path"] == str(sample_csv)


def test_preview_csv(client, user_headers, core_dataset):
    response = client.post(
        "/api/datasets/preview", json={"dataset_id": core_dataset}, headers=user_headers
    )

    assert response.status_code == 200
    preview = response.json["result"]["data_preview"]
    assert preview["columns"] == ["feature", "target"]
    assert preview["data"] == [[1, 0], [2, 1], [3, 0]]


def test_csv_preview_limit(client, user_headers, data_dir):
    csv = data_dir / "large.csv"
    csv.write_text("feature,target\n" + "".join(f"{i},0\n" for i in range(40)))

    response = client.post(
        "/api/datasets/get-csv-data", json={"path": [csv.name]}, headers=user_headers
    )

    assert response.status_code == 200
    result = response.json["result"]
    assert result["samples"] == 40
    assert result["displays"] == 30
    assert result["data"] == [[str(i), "0"] for i in range(30)]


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


@pytest.mark.parametrize("minimum_samples", [4])
def test_add_dataset_refuses_fewer_samples_than_the_node_minimum(
    client, user_headers, dataset_body, sample_csv, minimum_samples
):
    response = client.post("/api/datasets/add", json=dataset_body, headers=user_headers)

    assert response.status_code == 400
    assert (
        f"below the node's minimum required ({minimum_samples})"
        in response.json["message"]
    )


@pytest.mark.parametrize("missing", [None, "name", "tags", "desc"])
def test_default_dataset_missing_fields_return_json(
    client, user_headers, dataset_manager, mocker, missing
):
    add = mocker.patch.object(dataset_manager, "add_database", autospec=True)
    body = {"name": "MNIST dataset", "tags": ["#mnist"], "desc": "MNIST digits"}
    if missing is None:
        body = {}
    else:
        del body[missing]

    response = client.post(
        "/api/datasets/add-default-dataset",
        json=body,
        headers=user_headers,
    )

    assert response.status_code == 400
    assert response.is_json
    assert response.json == {
        "success": False,
        "result": None,
        "message": f"Missing required field: {missing or 'name'}",
    }
    add.assert_not_called()


def test_empty_dataset_list(client, user_headers):
    response = client.post("/api/datasets/list", json={}, headers=user_headers)
    assert response.status_code == 200
    assert response.json["result"] == []


def test_conflicting_dataset_tags(client, user_headers, dataset_body, core_dataset):
    response = client.post("/api/datasets/add", json=dataset_body, headers=user_headers)
    assert response.status_code == 400
    assert "conflicting tags: Sample" in response.json["message"]


@pytest.mark.parametrize(
    "updates",
    [
        {"type": "not-a-type"},
        {"tags": []},
        {"path": "sample.csv"},
    ],
)
def test_invalid_dataset_add(
    client, user_headers, dataset_body, updates, dataset_manager, mocker
):
    add = mocker.spy(dataset_manager, "add_database")
    response = client.post(
        "/api/datasets/add", json={**dataset_body, **updates}, headers=user_headers
    )
    assert response.status_code == 400
    assert response.json["success"] is False
    add.assert_not_called()


def test_add_missing_dataset_reports_manager_error(client, user_headers, dataset_body):
    response = client.post(
        "/api/datasets/add",
        json={**dataset_body, "path": ["missing.csv"]},
        headers=user_headers,
    )
    assert response.status_code == 400
    assert "missing.csv" in response.json["message"]


def test_preview_missing_source(client, user_headers, core_dataset, sample_csv):
    sample_csv.unlink()
    response = client.post(
        "/api/datasets/preview", json={"dataset_id": core_dataset}, headers=user_headers
    )
    assert response.status_code == 200
    assert response.json["result"]["dataset_id"] == core_dataset
    assert response.json["result"]["data_preview"] is None


def test_remove_unknown_dataset(client, user_headers):
    response = client.post(
        "/api/datasets/remove",
        json={"dataset_id": "dataset_missing"},
        headers=user_headers,
    )
    assert response.status_code == 400
    assert response.json["message"] == "Can not find specified dataset in the database"


@pytest.mark.parametrize("search,found", [("Sample", True), ("nonexistent", False)])
def test_search_datasets_by_name(client, user_headers, core_dataset, search, found):
    response = client.post(
        "/api/datasets/list", json={"search": search}, headers=user_headers
    )
    assert response.status_code == 200
    assert [row["dataset_id"] for row in response.json["result"]] == (
        [core_dataset] if found else []
    )


def test_update_unknown_dataset(client, user_headers):
    response = client.post(
        "/api/datasets/update",
        json={
            "dataset_id": "dataset_missing",
            "name": "Missing dataset",
            "tags": ["missing"],
            "desc": "Missing description",
        },
        headers=user_headers,
    )
    assert response.status_code == 400
    assert "Dataset with id dataset_missing not found" in response.json["message"]
