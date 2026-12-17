# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

"""Medical folder integration tests using synthetic NIfTI files and SQLite."""

import nibabel as nib
import numpy as np
import pytest
from fedbiomed.common.constants import DatasetTypes
from fedbiomed.common.dataloadingplan import DataLoadingPlan, MapperBlock
from fedbiomed.common.dataset_controller import MedicalFolderLoadingBlockTypes

PREFIX = "/api/datasets/medical-folder-dataset"
MAPPING = MedicalFolderLoadingBlockTypes.MODALITIES_TO_FOLDERS


@pytest.fixture
def app(node_app_factory):
    return node_app_factory()


@pytest.fixture
def subjects(data_dir):
    root = data_dir / "subjects"
    image = nib.Nifti1Image(np.zeros((2, 2, 2), dtype=np.float32), np.eye(4))
    for subject in ("subject1", "subject2"):
        for modality in ("T1", "T2"):
            folder = root / subject / modality
            folder.mkdir(parents=True)
            nib.save(image, folder / "sample.nii")
    return root


@pytest.fixture
def plan(dataset_manager):
    dlp = DataLoadingPlan()
    dlp.desc = "Test plan"
    dlp.target_dataset_type = DatasetTypes.MEDICAL_FOLDER
    dlp[MAPPING] = MapperBlock()
    dlp[MAPPING].map = {"T1": ["T1"], "T2": ["T2"]}
    dataset_manager.save_data_loading_plan(dlp)
    return dlp


def test_valid_root_delegates_to_core(client, user_headers, subjects):
    response = client.post(
        PREFIX + "/validate-root",
        json={"medical_folder_root": [subjects.name]},
        headers=user_headers,
    )
    assert response.status_code == 200
    assert response.json["result"]["valid"] is True
    assert sorted(response.json["result"]["modalities"]) == ["T1", "T2"]


def test_invalid_root_returns_validation_error(client, user_headers):
    response = client.post(
        PREFIX + "/validate-root",
        json={"medical_folder_root": ["missing"]},
        headers=user_headers,
    )
    assert response.status_code == 400
    assert response.json["message"].startswith("MedicalFolder root folder is not valid")


def test_add_medical_dataset_delegates_to_core(
    client, user_headers, dataset_manager, subjects
):
    body = {
        "medical_folder_root": [subjects.name],
        "name": "Medical sample",
        "tags": ["medical"],
        "desc": "Synthetic dataset",
        "dlp_id": None,
    }
    response = client.post(PREFIX + "/add", json=body, headers=user_headers)
    assert response.status_code == 200, response.json
    result = response.json["result"]
    saved = dataset_manager.get_dataset(result["dataset_id"])
    assert saved["data_type"] == "medical-folder"
    assert saved["shape"] == {"T1": [2, 2, 2], "T2": [2, 2, 2]}
    assert saved["path"] == str(subjects)
    assert saved["tags"] == result["tags"] == body["tags"]
    assert saved["name"] == body["name"]
    assert saved["description"] == body["desc"]
    assert "dlp_id" not in saved


def test_invalid_reference_csv(client, user_headers):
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
    assert response.json["message"] == "Reference demographics should be CSV or TSV"


@pytest.mark.parametrize("subject,valid", [("subject1", True), ("other", False)])
def test_reference_column_matches_subject_folders(
    client, user_headers, subjects, data_dir, subject, valid
):
    reference = data_dir / "reference.csv"
    reference.write_text(f"subject,group\n{subject},A\n")
    response = client.post(
        PREFIX + "/validate-reference-column",
        json={
            "medical_folder_root": [subjects.name],
            "reference_csv_path": [reference.name],
            "index_col": 0,
        },
        headers=user_headers,
    )

    assert response.status_code == 200
    result = response.json["result"]
    assert result["valid"] is valid
    if valid:
        assert result["subjects"] == {
            "intersection": ["subject1"],
            "missing_folders": [],
            "missing_entries": ["subject2"],
        }
    else:
        assert "does not correspond" in result["message"]


def test_list_dlps(client, user_headers, plan):
    result = client.post(
        "/api/datasets/list-dlps",
        json={"target_dataset_type": "medical-folder"},
        headers=user_headers,
    )
    assert result.status_code == 200
    assert result.json["result"] == {
        "index": [0],
        "columns": ["name", "id"],
        "data": [["Test plan", plan.dlp_id]],
    }


def test_read_dlp(client, user_headers, plan):
    response = client.post(
        "/api/datasets/read-dlp", json={"dlp_id": plan.dlp_id}, headers=user_headers
    )
    assert response.status_code == 200
    assert response.json["result"] == {"map": plan[MAPPING].map}


def test_read_dlp_rejects_missing_block(
    client, user_headers, dataset_manager, plan, mocker
):
    # A normal save always writes the associated block. Simulate an incomplete record.
    metadata, _ = plan.serialize()
    read = mocker.patch.object(
        dataset_manager, "get_dlp_by_id", autospec=True, return_value=(metadata, [])
    )
    response = client.post(
        "/api/datasets/read-dlp", json={"dlp_id": plan.dlp_id}, headers=user_headers
    )
    assert response.status_code == 400
    assert "database coherence error" in response.json["message"]
    read.assert_called_once_with(plan.dlp_id)


@pytest.mark.parametrize("in_use,status", [(False, 200), (True, 400)])
def test_delete_dlp(
    client, user_headers, dataset_manager, plan, subjects, in_use, status
):
    if in_use:
        dataset_manager.add_database(
            name="Medical sample",
            data_type="medical-folder",
            tags=["medical"],
            description="Synthetic dataset",
            path=str(subjects),
            data_loading_plan=plan,
        )
    response = client.post(
        PREFIX + "/delete-dlp", json={"dlp_id": plan.dlp_id}, headers=user_headers
    )
    assert response.status_code == status
    metadata, blocks = dataset_manager.get_dlp_by_id(plan.dlp_id)
    if in_use:
        assert "used by datasets: Medical sample" in response.json["message"]
        assert metadata["dlp_id"] == plan.dlp_id
        assert blocks
    else:
        assert response.json["result"] is True
        assert (metadata, blocks) == (None, [])


def test_validate_all_modalities_delegates(client, user_headers, subjects):
    (subjects / "subject2" / "T2" / "sample.nii").unlink()
    response = client.post(
        PREFIX + "/validate-all-modalities",
        json={
            "medical_folder_root": [subjects.name],
            "modalities": ["T1", "T2"],
            "reference_csv_path": None,
            "index_col": None,
            "dlp_id": None,
        },
        headers=user_headers,
    )
    assert response.status_code == 200, response.json
    assert response.json["result"] == {"valid": True, "subjects": ["subject1"]}
