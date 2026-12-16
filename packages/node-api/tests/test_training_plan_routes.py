# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

"""Training plan route integration tests against the node's SQLite database."""

import pytest


@pytest.fixture
def app(node_app_factory):
    return node_app_factory()


@pytest.fixture
def manager(services):
    return services["training_plan_manager"]


@pytest.fixture
def plan_id(manager, tmp_path):
    path = tmp_path / "plan.py"
    path.write_text("class SamplePlan:\n    pass\n")
    return manager.register_training_plan("Sample plan", "Synthetic plan", str(path))


def test_list_training_plans(client, user_headers, manager, plan_id, tmp_path):
    other = tmp_path / "other.py"
    other.write_text("class OtherPlan:\n    pass\n")
    manager.register_training_plan("Other plan", "Not a match", str(other))
    first = tmp_path / "first.py"
    first.write_text("class FirstPlan:\n    pass\n")
    first_id = manager.register_training_plan("Sample A", "Sorted first", str(first))
    response = client.post(
        "/api/training-plan/list",
        json={"sort_by": "name", "search": {"by": "name", "text": "sample"}},
        headers=user_headers,
    )
    assert response.status_code == 200
    plans = response.json["result"]
    assert [plan["training_plan_id"] for plan in plans] == [first_id, plan_id]
    assert all("hash" not in plan for plan in plans)


@pytest.mark.parametrize(
    "action,expected,message",
    [
        ("approve", "Approved", "training_plan {id} has been approved"),
        ("reject", "Rejected", "Training plan {id} has been rejected"),
        ("delete", None, "training_plan {id} has been deleted"),
    ],
)
def test_training_plan_mutations(
    client, user_headers, manager, plan_id, action, expected, message
):
    if action == "approve":
        manager.reject_training_plan(plan_id)
    response = client.post(
        f"/api/training-plan/{action}",
        json={"training_plan_id": plan_id, "notes": "note"},
        headers=user_headers,
    )
    assert response.status_code == 200
    assert response.json == {
        "success": True,
        "result": None,
        "message": message.format(id=plan_id),
    }
    stored = manager.get_training_plan_by_id(plan_id)
    if action == "delete":
        assert stored is None
    else:
        assert stored["training_plan_status"] == expected
        assert stored["notes"] == "note"


@pytest.mark.parametrize(
    "action,method",
    [
        ("approve", "approve_training_plan"),
        ("reject", "reject_training_plan"),
        ("delete", "delete_training_plan"),
        ("preview", "get_training_plan_by_id"),
    ],
)
def test_training_plan_missing_id(
    client, user_headers, manager, mocker, action, method
):
    operation = mocker.spy(manager, method)
    response = client.post(
        f"/api/training-plan/{action}", json={}, headers=user_headers
    )
    assert response.status_code == 400
    assert (
        response.json["message"]
        == "Please make sure all required fields have been filled"
    )
    operation.assert_not_called()


@pytest.mark.parametrize("found,status", [(True, 200), (False, 400)])
def test_training_plan_preview(client, user_headers, plan_id, found, status):
    target = plan_id if found else "missing"
    response = client.post(
        "/api/training-plan/preview",
        json={"training_plan_id": target},
        headers=user_headers,
    )
    assert response.status_code == status
    if found:
        plan = response.json["result"]
        assert plan["training_plan_id"] == plan_id
        assert plan["training_plan"] == "class SamplePlan:\n    pass\n"
        assert "hash" not in plan
    else:
        assert response.json["result"] is None
        assert "missing" in response.json["message"]


def test_training_plan_error(client, user_headers):
    response = client.post(
        "/api/training-plan/approve",
        json={"training_plan_id": "missing"},
        headers=user_headers,
    )
    assert response.status_code == 400
    assert (
        "no training plan matches provided training_plan_id missing"
        in response.json["message"]
    )
