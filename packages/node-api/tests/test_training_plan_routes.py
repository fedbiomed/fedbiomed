import pytest
from fedbiomed.common.exceptions import FedbiomedTrainingPlanSecurityManagerError


@pytest.fixture
def manager(services, mocker):
    manager = mocker.Mock()
    services["training_plan_manager"] = manager
    return manager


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
    "action,method,args,kwargs",
    [
        ("approve", "approve_training_plan", ("tp_test", "note"), {}),
        ("reject", "reject_training_plan", ("tp_test",), {"extra_notes": "note"}),
        ("delete", "delete_training_plan", ("tp_test",), {}),
    ],
)
def test_training_plan_mutations(
    client, user_headers, manager, action, method, args, kwargs
):
    body = {"training_plan_id": "tp_test", "notes": "note"}
    response = client.post(
        f"/api/training-plan/{action}", json=body, headers=user_headers
    )
    assert response.status_code == 200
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


def test_training_plan_preview(client, user_headers, manager):
    manager.get_training_plan_by_id.return_value = {
        "training_plan_id": "tp_test",
        "name": "test",
    }
    body = {"training_plan_id": "tp_test"}
    response = client.post(
        "/api/training-plan/preview", json=body, headers=user_headers
    )
    assert response.status_code == 200
    assert response.json["result"] == manager.get_training_plan_by_id.return_value
    manager.get_training_plan_by_id.return_value = None
    assert (
        client.post(
            "/api/training-plan/preview", json=body, headers=user_headers
        ).status_code
        == 400
    )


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
