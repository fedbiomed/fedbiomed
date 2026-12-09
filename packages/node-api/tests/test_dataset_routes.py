import pytest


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


@pytest.mark.parametrize("missing", [None, "name", "tags", "desc"])
def test_default_dataset_missing_fields_return_json(
    client, user_headers, services, mocker, missing
):
    manager = mocker.Mock()
    services["dataset_manager"] = manager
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
    assert not manager.mock_calls


def test_empty_dataset_list(client, user_headers):
    response = client.post("/api/datasets/list", json={}, headers=user_headers)
    assert response.status_code == 200
    assert response.json["result"] == []


def test_conflicting_dataset_tags(client, user_headers, dataset_body, saved_dataset):
    response = client.post("/api/datasets/add", json=dataset_body, headers=user_headers)
    assert response.status_code == 400
    assert response.json["success"] is False


@pytest.mark.parametrize(
    "updates",
    [
        {"type": "not-a-type"},
        {"tags": []},
        {"path": "sample.csv"},
        {"path": ["missing.csv"]},
    ],
)
def test_invalid_dataset_add(client, user_headers, dataset_body, updates):
    response = client.post(
        "/api/datasets/add", json={**dataset_body, **updates}, headers=user_headers
    )
    assert response.status_code == 400
    assert response.json["success"] is False


def test_preview_csv(client, user_headers, saved_dataset):
    response = client.post(
        "/api/datasets/preview",
        json={"dataset_id": saved_dataset["dataset_id"]},
        headers=user_headers,
    )
    assert response.status_code == 200
    preview = response.json["result"]["data_preview"]
    assert preview["columns"] == ["feature", "target"]
    assert preview["data"] == [[1, 0], [2, 1], [3, 0]]


def test_preview_missing_source(client, user_headers, data_dir, saved_dataset):
    (data_dir / "sample.csv").unlink()
    response = client.post(
        "/api/datasets/preview",
        json={"dataset_id": saved_dataset["dataset_id"]},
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


def test_csv_preview_limit(client, user_headers, data_dir):
    (data_dir / "many.csv").write_text(
        "feature,target\n" + "".join(f"{i},0\n" for i in range(40))
    )
    response = client.post(
        "/api/datasets/get-csv-data", json={"path": ["many.csv"]}, headers=user_headers
    )
    assert response.status_code == 200
    result = response.json["result"]
    assert result["samples"] == 40
    assert result["displays"] == 30
    assert len(result["data"]) == 30
    assert result["data"][0] == ["0", "0"]


def test_search_datasets_by_name(client, user_headers, saved_dataset):
    response = client.post(
        "/api/datasets/list", json={"search": "Sample"}, headers=user_headers
    )
    assert response.status_code == 200
    assert [item["dataset_id"] for item in response.json["result"]] == [
        saved_dataset["dataset_id"]
    ]
    response = client.post(
        "/api/datasets/list", json={"search": "nonexistent"}, headers=user_headers
    )
    assert response.status_code == 200
    assert response.json["result"] == []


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
