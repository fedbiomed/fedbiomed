import pytest
from fedbiomed.common.exceptions import FedbiomedTrainingPlanSecurityManagerError


@pytest.fixture
def manager(services):
    return services["training_plan_manager"]


def test_list_training_plans(client, user_headers, manager):
    manager.list_training_plans.return_value = [{"training_plan_id": "tp_test"}]
    search = {"by": "name", "text": "test"}
    response = client.post(
        "/api/training-plan/list",
        json={"sort_by": "name", "search": search},
        headers=user_headers,
    )
    assert response.status_code == 200
    assert response.json["result"] == manager.list_training_plans.return_value
    manager.list_training_plans.assert_called_once_with(
        sort_by="name", select_status=None, verbose=False, search=search
    )


@pytest.mark.parametrize(
    "action,method,args,kwargs,message",
    [
        (
            "approve",
            "approve_training_plan",
            ("tp_test", "note"),
            {},
            "training_plan tp_test has been approved",
        ),
        (
            "reject",
            "reject_training_plan",
            ("tp_test",),
            {"extra_notes": "note"},
            "Training plan tp_test has been rejected",
        ),
        (
            "delete",
            "delete_training_plan",
            ("tp_test",),
            {},
            "training_plan tp_test has been deleted",
        ),
    ],
)
def test_training_plan_mutations(
    client, user_headers, manager, action, method, args, kwargs, message
):
    body = {"training_plan_id": "tp_test", "notes": "note"}
    response = client.post(
        f"/api/training-plan/{action}", json=body, headers=user_headers
    )
    assert response.status_code == 200
    assert response.json == {"success": True, "result": None, "message": message}
    getattr(manager, method).assert_called_once_with(*args, **kwargs)


@pytest.mark.parametrize("action", ["approve", "reject", "delete", "preview"])
def test_training_plan_missing_id(client, user_headers, manager, action):
    assert (
        client.post(
            f"/api/training-plan/{action}", json={}, headers=user_headers
        ).status_code
        == 400
    )
    assert not manager.mock_calls


@pytest.mark.parametrize("found,status", [(True, 200), (False, 400)])
def test_training_plan_preview(client, user_headers, manager, found, status):
    manager.get_training_plan_by_id.return_value = (
        {"training_plan_id": "tp_test", "name": "test"} if found else None
    )
    response = client.post(
        "/api/training-plan/preview",
        json={"training_plan_id": "tp_test"},
        headers=user_headers,
    )
    assert response.status_code == status
    assert response.json["result"] == manager.get_training_plan_by_id.return_value


def test_training_plan_error(client, user_headers, manager):
    manager.approve_training_plan.side_effect = (
        FedbiomedTrainingPlanSecurityManagerError("test failure")
    )
    response = client.post(
        "/api/training-plan/approve",
        json={"training_plan_id": "tp_test"},
        headers=user_headers,
    )
    assert response.status_code == 400
    assert "test failure" in response.json["message"]
