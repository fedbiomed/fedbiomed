from fedbiomed.node.config import NodeConfig
from fedbiomed.node.dataset_manager import DatasetManager


def test_api_lists_datasets_registered_by_core(app, client, user_headers, data_dir):
    csv = data_dir / "sample.csv"
    csv.write_text("feature,target\n1,0\n2,1\n3,0\n")
    manager = DatasetManager(app.config["NODE_DB_PATH"])
    dataset_id = manager.add_database(
        name="Sample",
        data_type="csv",
        tags=["sample"],
        description="API integration test",
        path=str(csv),
    )

    response = client.post("/api/datasets/list", json={}, headers=user_headers)

    assert response.status_code == 200
    assert [dataset["dataset_id"] for dataset in response.json["result"]] == [
        dataset_id
    ]


def test_api_dataset_crud_visible_to_core(
    app, client, user_headers, data_dir, saved_dataset
):
    manager = DatasetManager(app.config["NODE_DB_PATH"])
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
    assert (data_dir / "sample.csv").is_file()


def test_core_removal_visible_to_api(app, client, user_headers, saved_dataset):
    manager = DatasetManager(app.config["NODE_DB_PATH"])
    manager.delete_dataset_by_id(saved_dataset["dataset_id"], recursive=True)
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
