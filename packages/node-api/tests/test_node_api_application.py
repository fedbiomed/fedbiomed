"""Integration checks for the Node API application."""

from unittest.mock import Mock

import pytest
from fedbiomed.common.constants import NODE_DATA_FOLDER, TrainingPlanApprovalStatus
from fedbiomed.common.message import ApprovalRequest
from fedbiomed.node.config import node_component
from fedbiomed.node.dataset_manager import DatasetManager
from fedbiomed_node_api.application import create_app
from flask_jwt_extended import create_access_token

TRAINING_PLAN = "class TutorialPlan:\n    def value(self):\n        return 1\n"


def make_app(root, monkeypatch, factory=create_app, **kwargs):
    node_component.initiate(str(root))
    monkeypatch.setenv("DATA_PATH", str(root / NODE_DATA_FOLDER))
    return factory(root, {"TESTING": True}, **kwargs)


def token(app):
    with app.app_context():
        return {"Authorization": "Bearer " + create_access_token(identity="test")}


def test_api_has_no_frontend_and_requires_authentication(tmp_path, monkeypatch):
    app = make_app(tmp_path / "node", monkeypatch)
    client = app.test_client()
    assert app.static_folder is None
    assert client.get("/").status_code == 404
    assert client.get("/static/missing.js").status_code == 404
    assert client.get("/api/config/node-id").status_code == 401
    response = client.get("/api/config/node-id", headers=token(app))
    assert response.status_code == 200
    assert response.json["result"]["node_id"] == app.config["ID"]
    assert "DEFAULT_ADMIN_CREDENTIAL" not in app.config


def test_two_apps_keep_node_state_separate(tmp_path, monkeypatch):
    first = make_app(tmp_path / "first", monkeypatch)
    second = make_app(tmp_path / "second", monkeypatch)
    assert first.config["ID"] != second.config["ID"]
    for app in (first, second, first):
        result = app.test_client().get("/api/config/node-id", headers=token(app))
        assert result.json["result"]["node_id"] == app.config["ID"]
    services = first.extensions["node_api_services"]
    other = second.extensions["node_api_services"]
    services["user_database"].table("Users").insert({"user_email": "first-only"})
    assert len(services["user_database"].table("Users")) == 2
    assert len(other["user_database"].table("Users")) == 1
    services["repository_file_sizes"]["test"] = 12
    assert not other["repository_file_sizes"]


def test_login_uses_application_database(tmp_path, monkeypatch):
    app = make_app(tmp_path / "node", monkeypatch)
    client = app.test_client()
    response = client.post(
        "/api/auth/token/login",
        json={
            "email": "admin@fedbiomed.gui",
            "password": "admin",
        },
    )
    assert response.status_code == 200
    assert (
        client.post(
            "/api/auth/token/login",
            json={
                "email": "admin@fedbiomed.gui",
                "password": "wrong",
            },
        ).status_code
        == 401
    )


def test_import_does_not_initialize_node(tmp_path):
    import os
    import subprocess
    import sys

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "from fedbiomed_node_api.application import create_app; "
                "import fedbiomed_node_api.routes; "
                "assert not any(n.startswith('fedbiomed_gui') for n in sys.modules)"
            ),
        ],
        env={**os.environ, "FBM_NODE_COMPONENT_ROOT": str(tmp_path / "missing")},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert not (tmp_path / "missing").exists()


def test_api_lists_datasets_registered_by_core(tmp_path, monkeypatch):
    app = make_app(tmp_path / "node", monkeypatch)
    csv = tmp_path / "node" / "data" / "sample.csv"
    csv.write_text("feature,target\n1,0\n2,1\n3,0\n")
    manager = DatasetManager(app.config["NODE_DB_PATH"])
    dataset_id = manager.add_database(
        name="Sample",
        data_type="csv",
        tags=["sample"],
        description="API integration test",
        path=str(csv),
    )
    response = app.test_client().post(
        "/api/datasets/list",
        json={},
        headers=token(app),
    )
    assert response.status_code == 200
    assert [dataset["dataset_id"] for dataset in response.json["result"]] == [
        dataset_id
    ]


def test_add_dataset_returns_saved_dataset(tmp_path, monkeypatch):
    app = make_app(tmp_path / "node", monkeypatch)
    (tmp_path / "node" / "data" / "sample.csv").write_text("id,age\na,1\nb,2\n")
    response = app.test_client().post(
        "/api/datasets/add",
        json={
            "name": "sample",
            "type": "csv",
            "tags": ["sample"],
            "desc": "API integration test",
            "path": ["sample.csv"],
        },
        headers=token(app),
    )
    assert response.status_code == 200
    assert response.json["result"]["name"] == "sample"
    assert response.json["result"]["tags"] == ["sample"]


def test_add_dataset_refuses_fewer_samples_than_the_node_minimum(tmp_path, monkeypatch):
    """The GUI applies the minimum of the node's configuration, as the CLI does."""
    monkeypatch.setenv("FBM_SECURITY_MINIMUM_SAMPLES", "3")
    app = make_app(tmp_path / "node", monkeypatch)
    (tmp_path / "node" / "data" / "sample.csv").write_text("id,age\na,1\nb,2\n")

    response = app.test_client().post(
        "/api/datasets/add",
        json={
            "name": "sample",
            "type": "csv",
            "tags": ["sample"],
            "desc": "API integration test",
            "path": ["sample.csv"],
        },
        headers=token(app),
    )

    assert response.status_code == 400
    assert "below the node's minimum required (3)" in response.json["message"]


@pytest.mark.parametrize("missing", [None, "name", "tags", "desc"])
def test_default_dataset_missing_fields_return_json(tmp_path, monkeypatch, missing):
    app = make_app(tmp_path / "node", monkeypatch)
    manager = Mock()
    app.extensions["node_api_services"]["dataset_manager"] = manager
    body = {"name": "MNIST dataset", "tags": ["#mnist"], "desc": "MNIST digits"}
    if missing is None:
        body = {}
    else:
        del body[missing]
    response = app.test_client().post(
        "/api/datasets/add-default-dataset", json=body, headers=token(app)
    )
    assert response.status_code == 400
    assert response.is_json
    assert response.json == {
        "success": False,
        "result": None,
        "message": f"Missing required field: {missing or 'name'}",
    }
    assert not manager.mock_calls


def test_csv_data_is_read_from_data_path(tmp_path, monkeypatch):
    app = make_app(tmp_path / "node", monkeypatch)
    (tmp_path / "node" / "data" / "reference.csv").write_text("id,age\na,1\nb,2\n")
    response = app.test_client().post(
        "/api/datasets/get-csv-data",
        json={"path": ["reference.csv"]},
        headers=token(app),
    )
    assert response.status_code == 200
    assert response.json["result"]["data"] == [["a", "1"], ["b", "2"]]


def test_medical_folder_root_is_resolved_in_data_path(tmp_path, monkeypatch):
    app = make_app(tmp_path / "node", monkeypatch)
    response = app.test_client().post(
        "/api/datasets/medical-folder-dataset/validate-root",
        json={"medical_folder_root": ["missing"]},
        headers=token(app),
    )
    assert response.status_code == 400
    assert response.json["message"].startswith("MedicalFolder root folder is not valid")


def test_training_plan_approval_requires_authentication(tmp_path, monkeypatch):
    """Approving or rejecting a requested plan needs a logged-in user."""
    app = make_app(tmp_path / "node", monkeypatch)
    manager = app.extensions["node_api_services"]["training_plan_manager"]
    request = ApprovalRequest(
        researcher_id="researcher_fixture",
        request_id="request_fixture",
        training_plan=TRAINING_PLAN,
        description="Synthetic tutorial",
    )
    assert manager.reply_training_plan_approval_request(request).success
    _, record = manager.check_training_plan_status(
        TRAINING_PLAN, TrainingPlanApprovalStatus.PENDING
    )
    body = {"training_plan_id": record["training_plan_id"]}
    client = app.test_client()

    for action, status in (
        ("approve", TrainingPlanApprovalStatus.APPROVED),
        ("reject", TrainingPlanApprovalStatus.REJECTED),
    ):
        assert client.post(f"/api/training-plan/{action}", json=body).status_code == 401
        assert not manager.check_training_plan_status(TRAINING_PLAN, status)[0]

        response = client.post(
            f"/api/training-plan/{action}", json=body, headers=token(app)
        )

        assert response.status_code == 200
        assert manager.check_training_plan_status(TRAINING_PLAN, status)[0]
