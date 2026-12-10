# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

"""Tutorial training plans need explicit approval, like any other plan."""

import pytest
from fedbiomed.common.constants import TrainingPlanApprovalStatus
from fedbiomed.common.exceptions import FedbiomedTrainingPlanSecurityManagerError
from fedbiomed.common.message import ApprovalRequest
from fedbiomed.node.training_plan_security_manager import TrainingPlanSecurityManager

SOURCE = "class TutorialPlan:\n    def value(self):\n        return 1\n"


def _manager(path):
    return TrainingPlanSecurityManager(
        str(path), "node_fixture", "Fixture node", "SHA256", True
    )


@pytest.mark.parametrize("gui", [False, True])
def test_application_approval_requires_authentication_and_survives_restart(
    tmp_path, monkeypatch, gui
):
    """Both application factories must use the approval manager."""
    from fedbiomed.node.config import NodeComponent
    from fedbiomed_node_api.application import create_app
    from flask_jwt_extended import create_access_token

    if gui:
        from fedbiomed_gui.server.application import create_app

    root = tmp_path / "node"
    config = NodeComponent().initiate(str(root))
    config.set("security", "training_plan_approval", "True")
    config.write()
    monkeypatch.setenv("DATA_PATH", str(root / "data"))

    app = create_app(root, {"TESTING": True})
    manager = app.extensions["node_api_services"]["training_plan_manager"]
    assert manager._tp_approval
    assert not manager._db.all()
    request = ApprovalRequest(
        researcher_id="researcher_fixture",
        request_id="request_fixture",
        training_plan=SOURCE,
        description="Synthetic tutorial",
    )
    assert manager.reply_training_plan_approval_request(request).success
    exists, record = manager.check_training_plan_status(
        SOURCE, TrainingPlanApprovalStatus.PENDING
    )
    assert exists
    identifier = record["training_plan_id"]

    for action, status in (
        ("approve", TrainingPlanApprovalStatus.APPROVED),
        ("reject", TrainingPlanApprovalStatus.REJECTED),
    ):
        client = app.test_client()
        body = {"training_plan_id": identifier}
        assert client.post(f"/api/training-plan/{action}", json=body).status_code == 401
        assert not manager.check_training_plan_status(SOURCE, status)[0]
        with app.app_context():
            headers = {
                "Authorization": "Bearer " + create_access_token(identity="test")
            }
        response = client.post(
            f"/api/training-plan/{action}", json=body, headers=headers
        )
        assert response.status_code == 200
        assert response.json["success"]
        manager._tinydb.close()
        app = create_app(root, {"TESTING": True})
        manager = app.extensions["node_api_services"]["training_plan_manager"]
        assert manager.check_training_plan_status(SOURCE, status)[0]
        assert manager.get_training_plan_by_id(identifier)["algorithm"] == "SHA256"
    manager._tinydb.close()


def test_fresh_tutorial_request_stays_pending_until_admin_approval(tmp_path):
    manager = _manager(tmp_path / "node.json")
    request = ApprovalRequest(
        researcher_id="researcher_fixture",
        request_id="request_fixture",
        training_plan=SOURCE,
        description="Synthetic tutorial",
    )
    assert manager.reply_training_plan_approval_request(request).success
    found, record = manager.check_training_plan_status(
        SOURCE, TrainingPlanApprovalStatus.PENDING
    )
    assert found
    manager.approve_training_plan(record["training_plan_id"])
    assert manager.check_training_plan_status(
        SOURCE, TrainingPlanApprovalStatus.APPROVED
    )[0]
    manager._tinydb.close()


def test_registration_cannot_reintroduce_automatic_default_type(tmp_path):
    manager = _manager(tmp_path / "node.json")
    source = tmp_path / "tutorial.txt"
    source.write_text(SOURCE)
    with pytest.raises(FedbiomedTrainingPlanSecurityManagerError):
        manager.register_training_plan(
            "tutorial", "Synthetic tutorial", str(source), training_plan_type="default"
        )
    assert manager.list_training_plans(verbose=False) == []
    manager._tinydb.close()
