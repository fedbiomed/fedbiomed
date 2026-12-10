import pytest
from fedbiomed.common.dataset_controller import MedicalFolderLoadingBlockTypes
from fedbiomed.common.exceptions import FedbiomedError
from fedbiomed_node_api.middlewares import medical_folder_dataset

PREFIX = "/api/datasets/medical-folder-dataset"


@pytest.fixture
def controller(mocker):
    return mocker.patch.object(
        medical_folder_dataset, "MedicalFolderController", autospec=True
    )


def test_valid_root_delegates_to_core(client, user_headers, data_dir, controller):
    controller.return_value.modalities = ["T1", "T2"]
    response = client.post(
        PREFIX + "/validate-root",
        json={"medical_folder_root": ["subjects"]},
        headers=user_headers,
    )
    assert response.status_code == 200
    assert response.json["result"] == {"valid": True, "modalities": ["T1", "T2"]}
    controller.assert_called_once_with(root=str(data_dir / "subjects"))


def test_invalid_root_returns_validation_error(client, user_headers, controller):
    controller.side_effect = FedbiomedError("invalid root")
    response = client.post(
        PREFIX + "/validate-root",
        json={"medical_folder_root": ["missing"]},
        headers=user_headers,
    )
    assert response.status_code == 400
    assert response.json["message"].startswith("MedicalFolder root folder is not valid")


def test_add_medical_dataset_delegates_to_core(
    client, user_headers, dataset_manager, data_dir, controller
):
    controller.return_value.modalities = ["T1"]
    dataset_manager.search_conflicting_tags.return_value = []
    dataset_manager.add_database.return_value = "dataset_test"
    dataset_manager.get_dataset.return_value = {"dataset_id": "dataset_test"}
    body = {
        "medical_folder_root": ["subjects"],
        "name": "Medical sample",
        "tags": ["medical"],
        "desc": "Synthetic dataset",
        "dlp_id": None,
    }
    response = client.post(PREFIX + "/add", json=body, headers=user_headers)
    assert response.status_code == 200, response.json
    dataset_manager.add_database.assert_called_once_with(
        name=body["name"],
        data_type="medical-folder",
        tags=body["tags"],
        description=body["desc"],
        path=str(data_dir / "subjects"),
        dataset_parameters={},
        data_loading_plan=None,
    )
    assert response.json["result"]["dataset_id"] == "dataset_test"


def test_invalid_reference_csv(client, user_headers, controller):
    controller.read_demographics.side_effect = FedbiomedError("invalid reference")
    response = client.post(
        PREFIX + "/validate-reference-column",
        json={
            "medical_folder_root": ["subjects"],
            "reference_csv_path": ["invalid.csv"],
            "index_col": 0,
        },
        headers=user_headers,
    )
    assert response.status_code == 400


def test_list_dlps(client, user_headers, dataset_manager):
    dataset_manager.list_dlps.return_value = [
        {"dlp_name": "Test plan", "dlp_id": "dlp_test"}
    ]
    result = client.post("/api/datasets/list-dlps", json={}, headers=user_headers)
    assert result.status_code == 200
    assert result.json["result"] == {
        "index": [0],
        "columns": ["name", "id"],
        "data": [["Test plan", "dlp_test"]],
    }


@pytest.mark.parametrize("found,status", [(True, 200), (False, 400)])
def test_read_dlp(client, user_headers, dataset_manager, found, status):
    kind = MedicalFolderLoadingBlockTypes.MODALITIES_TO_FOLDERS.value
    dataset_manager.get_dlp_by_id.return_value = (
        {"loading_blocks": {kind: "block_test"}},
        [{"dlb_id": "block_test", "map": {"T1": "t1"}}] if found else [],
    )
    response = client.post(
        "/api/datasets/read-dlp", json={"dlp_id": "dlp_test"}, headers=user_headers
    )
    assert response.status_code == status
    if found:
        assert response.json["result"] == {"map": {"T1": "t1"}}
    else:
        assert "database coherence error" in response.json["message"]


@pytest.mark.parametrize("status", [200, 400])
def test_delete_dlp(client, user_headers, dataset_manager, status):
    if status == 400:
        dataset_manager.remove_dlp_by_id.side_effect = FedbiomedError("test failure")
    response = client.post(
        PREFIX + "/delete-dlp", json={"dlp_id": "dlp_test"}, headers=user_headers
    )
    assert response.status_code == status
    if status == 200:
        assert response.json["result"] is True
        dataset_manager.remove_dlp_by_id.assert_called_once_with("dlp_test")
    else:
        assert "test failure" in response.json["message"]


def test_validate_all_modalities_delegates(client, user_headers, data_dir, controller):
    controller.return_value.subjects = ["subject1"]
    response = client.post(
        PREFIX + "/validate-all-modalities",
        json={
            "medical_folder_root": ["subjects"],
            "modalities": ["T1"],
            "reference_csv_path": None,
            "index_col": None,
            "dlp_id": None,
        },
        headers=user_headers,
    )
    assert response.status_code == 200, response.json
    assert response.json["result"] == {"valid": True, "subjects": ["subject1"]}
    controller.assert_called_once_with(
        root=str(data_dir / "subjects"),
        tabular_file=None,
        index_col=None,
        validate=True,
    )
