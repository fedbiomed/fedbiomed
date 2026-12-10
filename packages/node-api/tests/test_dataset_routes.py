import os

import pandas as pd
import pytest
from fedbiomed.common.exceptions import FedbiomedDatasetManagerError
from fedbiomed_node_api.routes import datasets


@pytest.fixture
def existing_csv(data_dir, dataset_body, mocker):
    path = str(data_dir.joinpath(*dataset_body["path"]))
    filesystem = mocker.patch.object(datasets, "os", wraps=os)
    filesystem.path = mocker.Mock(wraps=os.path)
    filesystem.path.isfile.side_effect = lambda candidate: candidate == path
    return path


def test_add_dataset_returns_saved_metadata(
    client, user_headers, dataset_body, dataset_manager, dataset_record
):
    dataset_manager.add_database.return_value = dataset_record["dataset_id"]
    dataset_manager.get_dataset.side_effect = {
        dataset_record["dataset_id"]: dataset_record
    }.get

    response = client.post("/api/datasets/add", json=dataset_body, headers=user_headers)

    assert response.status_code == 200
    assert response.json["result"]["dataset_id"] == dataset_record["dataset_id"]
    assert response.json["result"]["name"] == dataset_body["name"]
    assert response.json["result"]["tags"] == dataset_body["tags"]


@pytest.mark.parametrize("missing", [None, "name", "tags", "desc"])
def test_default_dataset_missing_fields_return_json(
    client, user_headers, dataset_manager, missing
):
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
    assert not dataset_manager.mock_calls


def test_empty_dataset_list(client, user_headers):
    response = client.post("/api/datasets/list", json={}, headers=user_headers)
    assert response.status_code == 200
    assert response.json["result"] == []


def test_conflicting_dataset_tags(
    client, user_headers, dataset_body, dataset_manager, dataset_record
):
    dataset_manager.search_conflicting_tags.return_value = [dataset_record]
    response = client.post("/api/datasets/add", json=dataset_body, headers=user_headers)
    assert response.status_code == 400
    assert response.json["success"] is False


@pytest.mark.parametrize(
    "updates",
    [
        {"type": "not-a-type"},
        {"tags": []},
        {"path": "sample.csv"},
    ],
)
def test_invalid_dataset_add(client, user_headers, dataset_body, updates):
    response = client.post(
        "/api/datasets/add", json={**dataset_body, **updates}, headers=user_headers
    )
    assert response.status_code == 400
    assert response.json["success"] is False


def test_add_missing_dataset_reports_manager_error(
    client, user_headers, dataset_body, dataset_manager
):
    dataset_manager.add_database.side_effect = FedbiomedDatasetManagerError(
        "Dataset file does not exist"
    )
    response = client.post(
        "/api/datasets/add",
        json={**dataset_body, "path": ["missing.csv"]},
        headers=user_headers,
    )
    assert response.status_code == 400
    assert response.json["message"] == "Dataset file does not exist"


def test_preview_csv(
    client, user_headers, dataset_record, dataset_manager, existing_csv
):
    dataset_manager.get_dataset.return_value = dataset_record
    dataset_manager.read_csv.return_value = pd.DataFrame(
        {"feature": [1, 2, 3], "target": [0, 1, 0]}
    )
    response = client.post(
        "/api/datasets/preview",
        json={"dataset_id": dataset_record["dataset_id"]},
        headers=user_headers,
    )
    assert response.status_code == 200
    preview = response.json["result"]["data_preview"]
    assert preview["columns"] == ["feature", "target"]
    assert preview["data"] == [[1, 0], [2, 1], [3, 0]]


def test_preview_missing_source(client, user_headers, dataset_record, dataset_manager):
    dataset_manager.get_dataset.return_value = dataset_record
    response = client.post(
        "/api/datasets/preview",
        json={"dataset_id": dataset_record["dataset_id"]},
        headers=user_headers,
    )
    assert response.status_code == 200
    assert response.json["result"]["data_preview"] is None


def test_remove_unknown_dataset(client, user_headers):
    response = client.post(
        "/api/datasets/remove",
        json={"dataset_id": "dataset_missing"},
        headers=user_headers,
    )
    assert response.status_code == 400


def test_csv_preview_limit(
    client, user_headers, dataset_body, dataset_manager, existing_csv
):
    dataset_manager.read_csv.return_value = pd.DataFrame(
        {"feature": [str(i) for i in range(40)], "target": ["0"] * 40}
    )
    response = client.post(
        "/api/datasets/get-csv-data",
        json={"path": dataset_body["path"]},
        headers=user_headers,
    )
    assert response.status_code == 200
    result = response.json["result"]
    assert result["samples"] == 40
    assert result["displays"] == 30
    assert len(result["data"]) == 30
    assert result["data"][0] == ["0", "0"]


@pytest.mark.parametrize("search,found", [("Sample", True), ("nonexistent", False)])
def test_search_datasets_by_name(
    client, user_headers, dataset_manager, dataset_record, search, found
):
    matching = [dataset_record]
    dataset_manager.search_datasets.side_effect = lambda query: (
        matching if query == "Sample" else []
    )
    response = client.post(
        "/api/datasets/list", json={"search": search}, headers=user_headers
    )
    assert response.status_code == 200
    assert response.json["result"] == (matching if found else [])


def test_update_unknown_dataset(client, user_headers, dataset_manager):
    dataset_manager.update_dataset.side_effect = FedbiomedDatasetManagerError(
        "Dataset not found"
    )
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
